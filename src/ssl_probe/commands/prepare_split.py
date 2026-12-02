"""Prepare group-disjoint probe manifests from a configured dataset and saved targets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from quick_convert.data.partitioning.cross_validation import assign_folds, fold_indices
from tqdm import tqdm

from ..paths import utterance_relative_path
from ..stats.folds import assignment_audit, group_balance_vectors, histogram
from ..stats.sampling import QuantileSample
from ..targets import TARGETS


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-config", type=Path, required=True)
    parser.add_argument("--smile-root", type=Path, required=True)
    parser.add_argument(
        "--target",
        choices=[name for name, target in TARGETS.items() if not target.resources],
        required=True,
    )
    parser.add_argument("--group-resource", default="spkid")
    parser.add_argument("--folds", type=int, default=20)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=115)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--balance", choices=["segments", "quantiles"], default="segments")
    parser.add_argument(
        "--percentiles", type=float, nargs="+", default=[0, 10, 25, 50, 75, 90, 95, 99, 100]
    )
    parser.add_argument("--quantile-samples", type=int, default=100000)
    args = parser.parse_args(argv)
    if args.quantile_samples <= 0 or args.seed < 0:
        parser.error("Quantile sample size must be positive; seed must be nonnegative")
    if (
        len(args.percentiles) < 2
        or args.percentiles[0] != 0
        or args.percentiles[-1] != 100
        or not all(np.isfinite(args.percentiles))
        or any(a >= b for a, b in zip(args.percentiles, args.percentiles[1:], strict=False))
    ):
        parser.error("Percentiles must increase strictly from 0 to 100")
    if args.balance == "segments" and (
        args.percentiles != [0, 10, 25, 50, 75, 90, 95, 99, 100] or args.quantile_samples != 100000
    ):
        parser.error("Quantile options require --balance quantiles")
    if args.folds < 2 or not 0 <= args.fold < args.folds:
        parser.error("Require at least 2 folds and a zero-based fold within that range")
    return args


def main(argv=None):
    args = parse_args(argv)
    target = TARGETS[args.target]
    print("Loading metadata and configured boundary audit; no audio decoding.", flush=True)
    dataset = instantiate(OmegaConf.load(args.dataset_config).dataset, load=[])
    rows, valid_counts, exclusions, groups = [], [], [], []
    sample = (
        QuantileSample(args.quantile_samples, args.seed) if args.balance == "quantiles" else None
    )
    target_max = -np.inf
    fingerprint = hashlib.sha256()
    seen = set()
    for row in tqdm(dataset, desc="Checking saved targets"):
        identity = str(utterance_relative_path(row.utt_id, row.split))
        if identity in seen:
            raise ValueError(f"Duplicate feature ID: {identity}")
        seen.add(identity)
        group = row.resources[args.group_resource].value
        if not isinstance(group, str) or not group.strip():
            raise ValueError(f"Missing group identity for {identity}")
        path = args.smile_root / f"{identity}.parquet"
        if not path.is_file():
            exclusions.append({"utt_id": identity, "reason": "missing_features"})
            continue
        # Schema/read failures are fatal: they are not a target validity policy.
        raw = torch.as_tensor(
            pd.read_parquet(path, columns=[target.source])[target.source].to_numpy().copy(),
            dtype=torch.float32,
        )
        values, mask = target.apply(raw)
        if not torch.isfinite(values[mask]).all():
            raise ValueError(f"Non-finite transformed target for {identity}")
        count = int(mask.sum())
        if not count:
            exclusions.append({"utt_id": identity, "reason": "no_valid_target"})
            continue
        if sample is not None:
            selected = values[mask].numpy()
            target_max = max(target_max, float(selected.max()))
            fingerprint.update(identity.encode() + b"\0")
            fingerprint.update(len(selected).to_bytes(8, "little"))
            fingerprint.update(selected.tobytes())
            sample.update(np.column_stack((raw[mask].numpy(), selected)))
        rows.append(row)
        valid_counts.append(count)
        groups.append(group)
    if not rows:
        raise ValueError("No samples have usable saved targets")
    baseline = assign_folds(groups, n_splits=args.folds, seed=args.seed)
    assignments = baseline
    distribution = None
    if sample is not None:
        sample.trim()
        cuts = (
            np.unique(np.percentile(sample.values[:, 1], args.percentiles[1:-1]))
            if len(args.percentiles) > 2
            else np.empty(0)
        )
        cuts = cuts[cuts < target_max]  # Avoid an empty final bin at a tied maximum.
        histograms = []
        second_fingerprint = hashlib.sha256()
        for row, expected in tqdm(
            list(zip(rows, valid_counts, strict=True)), desc="Counting target bins"
        ):
            identity = str(utterance_relative_path(row.utt_id, row.split))
            raw = torch.as_tensor(
                pd.read_parquet(args.smile_root / f"{identity}.parquet", columns=[target.source])[
                    target.source
                ]
                .to_numpy()
                .copy(),
                dtype=torch.float32,
            )
            values, mask = target.apply(raw)
            selected = values[mask].numpy()
            if len(selected) != expected or not np.isfinite(selected).all():
                raise ValueError(f"Saved targets changed during preparation: {identity}")
            second_fingerprint.update(identity.encode() + b"\0")
            second_fingerprint.update(len(selected).to_bytes(8, "little"))
            second_fingerprint.update(selected.tobytes())
            histograms.append(histogram(selected, cuts))
        if fingerprint.digest() != second_fingerprint.digest():
            raise ValueError("Saved targets changed between quantile and histogram scans")
        histograms = np.array(histograms)
        vectors, weights = group_balance_vectors(groups, histograms)
        assignments = assign_folds(
            groups,
            n_splits=args.folds,
            seed=args.seed,
            balance_vectors=vectors,
            balance_weights=weights,
        )
        baseline_audit = assignment_audit(
            groups, histograms, baseline, args.folds, vectors, weights
        )
        selected_audit = assignment_audit(
            groups, histograms, assignments, args.folds, vectors, weights
        )
        distribution = {
            "scale": "probe_target",
            "valid_target_sha256": fingerprint.hexdigest(),
            "requested_percentiles": args.percentiles,
            "upper_inclusive_cut_values": cuts.tolist(),
            "boundary_quantile_sample_size": len(sample.values),
            "boundaries_exact": len(sample.values) == sum(valid_counts),
            "global_bin_counts": histograms.sum(axis=0).tolist(),
            "global_cdf_at_cuts": (
                histograms.sum(axis=0).cumsum()[:-1] / histograms.sum()
            ).tolist(),
            "objective_weights": {"bins": weights[:-2].tolist(), "valid_frames": 1, "groups": 1},
            "baseline_group_assignments": baseline,
            "count_baseline": baseline_audit,
            "selected": selected_audit,
            "cdf_gap_change": selected_audit["max_cdf_gap_at_cuts"]
            - baseline_audit["max_cdf_gap_at_cuts"],
            "notes": [
                "Cut values are fitted on a bounded uniform frame sample; per-fold bin counts/CDFs use all valid source frames.",
                "Tied boundaries collapse. CDFs use <= cut; no interpolation or claim of exact per-fold percentiles.",
                "Matching labels is a predefined stratification policy, not a blind external-test design.",
                "Rare-bin support is a necessary feasibility check, not proof of achievable exact balance.",
            ],
        }

    train, val = fold_indices(groups, assignments, fold=args.fold)
    group_overlap = {groups[index] for index in train} & {groups[index] for index in val}
    if group_overlap:
        raise ValueError("Train/validation group leakage")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 2,
        "source_config": str(args.dataset_config),
        "source_config_sha256": hashlib.sha256(args.dataset_config.read_bytes()).hexdigest(),
        "smile_root": str(args.smile_root),
        "target": args.target,
        "group_resource": args.group_resource,
        "folds": args.folds,
        "held_out_fold": args.fold,
        "seed": args.seed,
        "assignment_policy": "group-disjoint, balance " + args.balance,
        "distribution_balance": distribution,
        "input_segments": len(dataset.rows),
        "eligible_segments": len(rows),
        "excluded_counts": dict(Counter(item["reason"] for item in exclusions)),
        "exclusions": exclusions,
        "group_assignments": assignments,
        "group_overlap": sorted(group_overlap),
        "partitions": {},
    }
    for name, indices in (("train", train), ("val", val)):
        manifest = args.out_dir / f"{name}.csv"
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["utt_id", "path", "split", "start", "end", "spkid"]
            )
            writer.writeheader()
            for index in indices:
                row = rows[index]
                writer.writerow(
                    {
                        "utt_id": str(utterance_relative_path(row.utt_id, row.split)),
                        "path": str(Path(row.path).resolve()),
                        "split": row.split or "",
                        "start": row.start if row.start is not None else "",
                        "end": row.end if row.end is not None else "",
                        "spkid": groups[index],
                    }
                )
        durations = [
            rows[index].end - (rows[index].start or 0)
            for index in indices
            if rows[index].end is not None
        ]
        report["partitions"][name] = {
            "manifest": str(manifest),
            "segments": len(indices),
            "speakers": len({groups[index] for index in indices}),
            "source_valid_target_frames": sum(valid_counts[index] for index in indices),
            "bounded_audio_hours": sum(durations) / 3600,
            "unbounded_segments": sum(rows[index].end is None for index in indices),
        }
    (args.out_dir / "split_audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "partitions": report["partitions"],
                "excluded_counts": report["excluded_counts"],
                "group_overlap": [],
                "distribution_comparison": {
                    "baseline_max_cdf_gap": distribution["count_baseline"]["max_cdf_gap_at_cuts"],
                    "selected_max_cdf_gap": distribution["selected"]["max_cdf_gap_at_cuts"],
                    "rare_bin_constraints": [
                        item
                        for item in distribution["selected"]["bin_support"]
                        if item["insufficient_groups_for_all_folds"]
                    ],
                }
                if distribution
                else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
