import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from quick_convert.data import BaseDataset, MetadataSample
from quick_convert.data.resources import ResourceCollection, ResourceRef

from ssl_probe.commands import prepare_split
from ssl_probe.dataset import FrameDataset
from ssl_probe.targets import TARGETS


def row(root, identity, group, split=None):
    return MetadataSample(
        utt_id=identity,
        path=root / "never-decoded.mp4",
        split=split,
        start=97.713,
        end=100.793,
        resources=ResourceCollection.from_refs(
            [ResourceRef(name="spkid", kind="text", value=group)]
        ),
    )


def test_prepares_disjoint_manifest_roundtrip_with_eligibility_audit(tmp_path, monkeypatch):
    rows = [
        row(tmp_path, f"{group}-{take}", group, "source" if take == 0 else None)
        for group in ("a", "b", "c", "d")
        for take in range(2)
    ]
    rows += [row(tmp_path, "missing", "a"), row(tmp_path, "nan", "a"), row(tmp_path, "zero", "b")]
    root = tmp_path / "features"
    root.mkdir()
    for item in rows:
        if item.utt_id == "missing":
            continue
        identity = str(Path(item.split) / item.utt_id) if item.split else item.utt_id
        output = root / f"{identity}.parquet"
        output.parent.mkdir(exist_ok=True)
        values = (
            [np.nan] if item.utt_id == "nan" else [0] if item.utt_id == "zero" else [0, 0.01, 0.02]
        )
        pd.DataFrame({TARGETS["jitter"].source: values}).to_parquet(output)
    config = tmp_path / "dataset.yaml"
    config.write_text("dataset: {}\n")

    def metadata_only(config, **kwargs):
        assert kwargs == {"load": []}
        return BaseDataset(rows=rows, load=[])

    monkeypatch.setattr(prepare_split, "instantiate", metadata_only)
    out = tmp_path / "split"
    args = [
        "--dataset-config",
        str(config),
        "--smile-root",
        str(root),
        "--target",
        "jitter",
        "--folds",
        "2",
        "--seed",
        "115",
        "--out-dir",
        str(out),
    ]
    prepare_split.main(args)
    report = json.loads((out / "split_audit.json").read_text())
    assert report["eligible_segments"] == 8
    assert report["excluded_counts"] == {"missing_features": 1, "no_valid_target": 2}
    assert report["group_overlap"] == []
    partitions = {}
    for name in ("train", "val"):
        with (out / f"{name}.csv").open() as stream:
            partitions[name] = list(csv.DictReader(stream))
        assert len(partitions[name]) == 4
        assert report["partitions"][name]["source_valid_target_frames"] == 8
    assert {r["spkid"] for r in partitions["train"]}.isdisjoint(
        r["spkid"] for r in partitions["val"]
    )
    assert {r["utt_id"] for r in partitions["train"] + partitions["val"]} == {
        f"source/{group}-0" for group in ("a", "b", "c", "d")
    } | {f"{group}-1" for group in ("a", "b", "c", "d")}

    class Encoder:
        sample_rate = 16000
        frame_hz = 50.0
        feature_dim = 8

        def eval(self):
            return self

    dataset = FrameDataset(
        content_encoder=Encoder(),
        target=TARGETS["jitter"],
        smile_root=root,
        manifest_path=out / "train.csv",
    )
    assert dataset.frame_lengths == [154] * 4
    stats = dataset.compute_target_standardization()
    assert stats.count == 8
    assert stats.mean == pytest.approx(np.log1p([0.01, 0.02]).mean())
    first = (out / "train.csv").read_bytes()
    prepare_split.main(args)
    assert (out / "train.csv").read_bytes() == first


@pytest.mark.parametrize("folds,fold", [(1, 0), (2, -1), (2, 2)])
def test_invalid_fold_selection(folds, fold):
    with pytest.raises(SystemExit):
        prepare_split.parse_args(
            [
                "--dataset-config",
                "x.yaml",
                "--smile-root",
                "features",
                "--target",
                "jitter",
                "--out-dir",
                "out",
                "--folds",
                str(folds),
                "--fold",
                str(fold),
            ]
        )


def test_reference_launcher_reproduces_frozen_jitter_settings(tmp_path):
    import os
    import shlex
    import subprocess

    from ssl_probe.commands.train import parse_args

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_jitter_reference.sh"
    result = subprocess.run(
        ["bash", str(script), "example", str(tmp_path), "/features"],
        env={**os.environ, "DRY_RUN": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    command = shlex.split(result.stdout.removeprefix("command:"))
    assert command[:4] == ["uv", "run", "ssl-probe", "train"]
    args = parse_args(command[4:])
    assert (args.encoder, args.encoder_kwargs, args.layer_fusion) == (
        "spear",
        {"layer": None},
        "weighted-sum",
    )
    assert (args.context_size, args.hidden_dim, args.frame_batch_size) == (7, [512], 256)
    assert args.inference_frame_budget == 2560
    assert not args.train_encoder
    assert args.batch_mode == "frames"
    assert (args.target, args.target_normalization) == ("jitter", "standardize")
    assert (args.max_steps, args.val_check_interval, args.seed) == (10000, 2000, 115)


def test_quantile_balance_compares_all_folds_and_freezes_assignments(tmp_path, monkeypatch):
    rows = [row(tmp_path, f"g{index:02}", f"g{index:02}") for index in range(60)]
    root = tmp_path / "features"
    root.mkdir()
    for index, item in enumerate(rows):
        value = [0.001, 0.01, 0.2][index % 3]
        pd.DataFrame({TARGETS["jitter"].source: [value] * 100}).to_parquet(
            root / f"{item.utt_id}.parquet"
        )
    monkeypatch.setattr(
        prepare_split, "instantiate", lambda config, **kwargs: BaseDataset(rows=rows, load=[])
    )
    config = tmp_path / "dataset.yaml"
    config.write_text("dataset: {}\n")
    out = tmp_path / "balanced"
    args = [
        "--dataset-config",
        str(config),
        "--smile-root",
        str(root),
        "--target",
        "jitter",
        "--folds",
        "5",
        "--seed",
        "7",
        "--balance",
        "quantiles",
        "--out-dir",
        str(out),
    ]
    prepare_split.main(args)
    report = json.loads((out / "split_audit.json").read_text())
    audit = report["distribution_balance"]
    assert audit["boundaries_exact"]
    assert len(audit["valid_target_sha256"]) == 64
    assert audit["global_bin_counts"] == [2000, 2000, 2000]
    assert audit["selected"]["objective"] < audit["count_baseline"]["objective"]
    assert audit["selected"]["max_cdf_gap_at_cuts"] == pytest.approx(0)
    assert audit["count_baseline"]["max_cdf_gap_at_cuts"] > 0
    assert sum(fold["valid_frames"] for fold in audit["selected"]["folds"]) == 6000
    assert all(fold["groups"] == 12 for fold in audit["selected"]["folds"])
    assert not any(
        item["insufficient_groups_for_all_folds"] for item in audit["selected"]["bin_support"]
    )
    assignment = report["group_assignments"]
    prepare_split.main(args)
    assert json.loads((out / "split_audit.json").read_text())["group_assignments"] == assignment


def test_clac_config_materializes_filename_identity_without_decoding(tmp_path, monkeypatch):
    import torchaudio
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    directory = tmp_path / "max_phonation"
    directory.mkdir()
    (directory / "spk1.wav").touch()
    monkeypatch.setenv("QUICK_CONVERT_CLAC_ROOT", str(tmp_path))
    monkeypatch.setattr(
        torchaudio,
        "load",
        lambda *args, **kwargs: pytest.fail("Decoded audio during metadata preparation"),
    )
    path = Path(__file__).resolve().parents[1] / "configs/datasets/clac_max_phonation.yaml"
    dataset = instantiate(OmegaConf.load(path).dataset, load=[])
    assert dataset[0].utt_id == "max_phonation/spk1"
    assert dataset[0].resources["spkid"].value == "spk1"


@pytest.mark.parametrize(
    "percentiles", [[1, 50, 100], [0, 100, 99], [0, 50, 50, 100], [0, float("nan"), 100]]
)
def test_bad_percentile_grids(percentiles):
    with pytest.raises(SystemExit):
        prepare_split.parse_args(
            [
                "--dataset-config",
                "data.yaml",
                "--smile-root",
                "features",
                "--target",
                "jitter",
                "--out-dir",
                "out",
                "--balance",
                "quantiles",
                "--percentiles",
                *map(str, percentiles),
            ]
        )
