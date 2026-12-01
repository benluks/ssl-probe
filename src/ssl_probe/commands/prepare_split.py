"""Prepare group-disjoint probe manifests from a configured dataset and saved targets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from quick_convert.data.partitioning.cross_validation import assign_folds, fold_indices
from tqdm import tqdm

from ..paths import utterance_relative_path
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
    args = parser.parse_args(argv)
    if args.folds < 2 or not 0 <= args.fold < args.folds:
        parser.error("Require at least 2 folds and a zero-based fold within that range")
    return args


def main(argv=None):
    args = parse_args(argv)
    target = TARGETS[args.target]
    print("Loading metadata and configured boundary audit; no audio decoding.", flush=True)
    dataset = instantiate(OmegaConf.load(args.dataset_config).dataset, load=[])
    rows, valid_counts, exclusions, groups = [], [], [], []
    seen = set()
    for row in tqdm(dataset.rows, desc="Checking saved targets"):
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
        rows.append(row)
        valid_counts.append(count)
        groups.append(group)
    if not rows:
        raise ValueError("No samples have usable saved targets")
    assignments = assign_folds(groups, n_splits=args.folds, seed=args.seed)
    train, val = fold_indices(groups, assignments, fold=args.fold)
    group_overlap = {groups[index] for index in train} & {groups[index] for index in val}
    if group_overlap:
        raise ValueError("Train/validation group leakage")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "source_config": str(args.dataset_config),
        "source_config_sha256": hashlib.sha256(args.dataset_config.read_bytes()).hexdigest(),
        "smile_root": str(args.smile_root),
        "target": args.target,
        "group_resource": args.group_resource,
        "folds": args.folds,
        "held_out_fold": args.fold,
        "seed": args.seed,
        "assignment_policy": "group-disjoint, balance retained segment counts",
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
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
