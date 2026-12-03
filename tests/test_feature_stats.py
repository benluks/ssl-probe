import json

import numpy as np
import pandas as pd
import pytest

from ssl_probe.commands.feature_stats import FeatureStats, QuantileSample, main, parse_args
from ssl_probe.targets import TARGETS


def test_registry_masks_transforms_and_zero_accounting():
    stats = FeatureStats(TARGETS["jitter"], sample_size=100, seed=0)
    stats.update(np.array([0, 0.1, 0.3, np.nan]), "a")
    report = stats.report()
    assert (report["rows"], report["finite"], report["zeros"], report["valid"]) == (4, 3, 1, 2)
    assert report["raw_valid"]["mean"] == pytest.approx(0.2)
    assert report["probe_target"]["mean"] == pytest.approx(np.log1p([0.1, 0.3]).mean())
    assert report["quantiles_exact"]
    hnr = FeatureStats(TARGETS["hnr"], sample_size=100, seed=0)
    hnr.update(np.array([0, -2, 6, np.nan]), "a")
    assert hnr.report()["raw_valid"]["mean"] == pytest.approx(2)
    assert hnr.report()["valid"] == 2


def test_weighted_and_speaker_equal_variance_decomposition():
    stats = FeatureStats(TARGETS["shimmer"], sample_size=100, seed=0)
    stats.update(np.array([1, 3]), "a")
    stats.update(np.array([5]), "a")
    stats.update(np.array([10]), "b")
    report = stats.report()
    values = np.array([1, 3, 5, 10])
    variation = report["speaker_variation"]["raw_valid"]
    assert report["raw_valid"]["mean"] == pytest.approx(values.mean())
    assert report["raw_valid"]["std"] ** 2 == pytest.approx(values.var())
    assert variation["frame_weighted_within_variance"] == pytest.approx(2)
    assert variation["frame_weighted_within_variance"] + variation[
        "frame_weighted_between_variance"
    ] == pytest.approx(values.var())
    assert variation["speaker_equal_mean"] == pytest.approx(6.5)
    assert variation["speaker_equal_within_variance"] == pytest.approx(4 / 3)
    assert report["per_speaker"]["a"]["raw_valid"]["count"] == 3


def test_quantile_sample_keeps_exact_smallest_priorities_across_chunks():
    sample = QuantileSample(17, 11)
    values = np.column_stack((np.arange(1000), np.arange(1000)))
    for chunk in np.array_split(values, 41):
        sample.update(chunk)
    sample.trim()
    keys = np.random.default_rng(11).random(1000)
    expected = np.argsort(keys)[:17]
    assert set(sample.values[:, 0]) == set(expected)
    assert len(sample.keys) == 17


def test_parquet_audit_ignores_timestamps_and_handles_missing_schema(tmp_path):
    root = tmp_path / "features"
    root.mkdir()
    columns = [TARGETS[key].source for key in ("jitter", "shimmer", "hnr")]
    frame = pd.DataFrame({column: [0.0, 1.0, np.nan] for column in columns})
    frame["start"] = [0, 1, 2]
    frame["end"] = [1, 2, 3]
    frame.to_parquet(root / "a-1.parquet")
    missing = pd.DataFrame({column: [np.nan] for column in columns})
    missing["start"] = [0.0]
    missing["end"] = [0.01]
    missing.to_parquet(root / "b-1.parquet")
    frame.iloc[:0].to_parquet(root / "c-1.parquet")
    pd.DataFrame({"start": [0]}).to_parquet(root / "d-1.parquet")
    output = tmp_path / "stats.json"
    with pytest.raises(SystemExit):
        main(
            [
                "--feature-root",
                str(root),
                "--out",
                str(output),
                "--targets",
                "jitter",
                "shimmer",
                "hnr",
                "--speaker-regex",
                r"^([a-z])-",
                "--quantile-samples",
                "20",
            ]
        )
    report = json.loads(output.read_text())
    assert report["scanned_files"] == 4
    assert report["all_selected_features_nonfinite"] == ["b-1"]
    assert report["empty_files"] == ["c-1"]
    assert len(report["read_errors"]) == 1
    assert report["features"]["jitter"]["rows"] == 4
    assert report["features"]["jitter"]["valid"] == 1
    assert "start" not in report["features"]


def test_dataset_grouping_uses_resources_without_audio_loading(tmp_path, monkeypatch):
    from hydra import utils
    from quick_convert.data import BaseDataset, MetadataSample
    from quick_convert.data.resources import ResourceCollection, ResourceRef

    root = tmp_path / "features"
    root.mkdir()
    for name in ("a", "b", "extra"):
        pd.DataFrame({TARGETS["shimmer"].source: [1.0]}).to_parquet(root / f"{name}.parquet")
    rows = [
        MetadataSample(
            utt_id=name,
            path=tmp_path / "missing-audio.mp4",
            resources=ResourceCollection.from_refs(
                [ResourceRef(name="spkid", kind="text", value="linked")]
            ),
        )
        for name in ("a", "b", "missing")
    ]

    def metadata_only(config, **kwargs):
        assert kwargs["load"] == []
        return BaseDataset(rows=rows, load=[])

    monkeypatch.setattr(utils, "instantiate", metadata_only)
    config = tmp_path / "data.yaml"
    config.write_text("dataset: {}\n")
    out = tmp_path / "stats.json"
    main(
        [
            "--feature-root",
            str(root),
            "--out",
            str(out),
            "--dataset-config",
            str(config),
            "--targets",
            "shimmer",
        ]
    )
    report = json.loads(out.read_text())
    assert report["scanned_files"] == 2
    assert report["missing_feature_ids"] == ["missing"]
    assert report["features"]["shimmer"]["speakers_with_valid_frames"] == 1
    assert report["features"]["shimmer"]["per_speaker"]["linked"]["raw_valid"]["count"] == 2


@pytest.mark.parametrize(
    "extra", [["--quantile-samples", "0"], ["--limit", "-1"], ["--speaker-regex", "abc"]]
)
def test_invalid_sampling_and_grouping_arguments(extra):
    with pytest.raises(SystemExit):
        parse_args(["--feature-root", "features", "--out", "stats.json", *extra])


def test_joint_strata_preserve_equal_speaker_statistics_and_missing_coverage(tmp_path, monkeypatch):
    from hydra import utils
    from quick_convert.data import BaseDataset, MetadataSample
    from quick_convert.data.resources import ResourceCollection, ResourceRef

    root = tmp_path / "features"
    root.mkdir()
    definitions = [
        ("a1", "a", "treated", "topic", [1.0] * 10),
        ("a2", "a", "treated", "topic", [3.0]),
        ("b", "b", "treated", "topic", [10.0]),
        ("c", "c", "control", "topic", [5.0, float("nan")]),
        ("missing", "d", "treated", "topic", None),
        ("invalid", "e", "control", "other", [0.0, float("nan")]),
        ("empty", "f", "control", "other", []),
    ]
    rows = []
    for name, speaker, cohort, topic, values in definitions:
        rows.append(
            MetadataSample(
                utt_id=name,
                path=tmp_path / "not-decoded.wav",
                start=0.0,
                end=2.0,
                resources=ResourceCollection.from_refs(
                    [
                        ResourceRef(name=key, kind="text", value=value)
                        for key, value in (("spkid", speaker), ("cohort", cohort), ("topic", topic))
                    ]
                ),
            )
        )
        if values is not None:
            pd.DataFrame({TARGETS["shimmer"].source: values}).to_parquet(root / f"{name}.parquet")

    def metadata_only(config, **kwargs):
        assert kwargs["load"] == []
        return BaseDataset(rows=rows, load=[])

    monkeypatch.setattr(utils, "instantiate", metadata_only)
    config = tmp_path / "dataset.yaml"
    config.write_text("dataset: {}\n")
    out = tmp_path / "report.json"
    args = [
        "--feature-root",
        str(root),
        "--dataset-config",
        str(config),
        "--group-resources",
        "cohort",
        "topic",
        "--targets",
        "shimmer",
        "--quantile-samples",
        "20",
        "--out",
        str(out),
    ]
    main(args)
    report = json.loads(out.read_text())
    groups = {(g["resources"]["cohort"], g["resources"]["topic"]): g for g in report["groups"]}
    treated = groups["treated", "topic"]
    assert treated["indexed_segments"] == 4
    assert treated["indexed_speakers"] == 3
    assert treated["missing_feature_files"] == 1
    assert treated["readable_files"] == 3
    assert treated["indexed_bounded_audio_hours"] == pytest.approx(8 / 3600)
    stats = treated["features"]["shimmer"]
    assert stats["speakers_with_valid_frames"] == 2
    assert stats["raw_valid"]["mean"] == pytest.approx(23 / 12)
    assert stats["speaker_variation"]["raw_valid"]["speaker_equal_mean"] == pytest.approx(
        (13 / 11 + 10) / 2
    )
    assert groups["control", "other"]["features"]["shimmer"]["valid"] == 0
    assert groups["control", "other"]["empty_files"] == 1
    assert (
        sum(g["features"]["shimmer"]["valid"] for g in groups.values())
        == report["features"]["shimmer"]["valid"]
    )
    main(args)
    assert json.loads(out.read_text()) == report


@pytest.mark.parametrize(
    "extra",
    [
        ["--group-resources", "cohort"],
        ["--dataset-config", "data.yaml", "--group-resources", "cohort", "cohort"],
    ],
)
def test_invalid_stratum_arguments(extra):
    with pytest.raises(SystemExit):
        parse_args(["--feature-root", "features", "--out", "report.json", *extra])
