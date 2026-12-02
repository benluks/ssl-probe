"""Construct and audit additive target summaries for group-disjoint folds."""

import numpy as np


def histogram(values, cuts):
    """CDF-compatible bins: (-inf, cut_1], ..., (cut_last, inf)."""
    return np.bincount(np.searchsorted(cuts, values, side="left"), minlength=len(cuts) + 1)


def group_balance_vectors(groups, row_histograms):
    by_group = {}
    for group, counts in zip(groups, row_histograms, strict=True):
        if group not in by_group:
            by_group[group] = np.zeros(len(counts) + 2, dtype=np.float64)
        by_group[group][:-2] += counts
        by_group[group][-2] += counts.sum()
    for vector in by_group.values():
        vector[-1] = 1  # Each participant is an indivisible group.
    active = row_histograms.sum(axis=0) > 0
    weights = np.r_[active.astype(float) / active.sum(), 1.0, 1.0]
    return by_group, weights


def assignment_audit(groups, histograms, assignments, n_splits, vectors, weights):
    global_histogram = histograms.sum(axis=0)
    global_cdf = global_histogram.cumsum()[:-1] / global_histogram.sum()
    folds = []
    loads = []
    for fold in range(n_splits):
        indices = [index for index, group in enumerate(groups) if assignments[group] == fold]
        counts = histograms[indices].sum(axis=0)
        fold_groups = {groups[index] for index in indices}
        loads.append(np.sum([vectors[group] for group in sorted(fold_groups)], axis=0))
        proportions = counts / counts.sum()
        folds.append(
            {
                "fold": fold,
                "groups": len(fold_groups),
                "segments": len(indices),
                "valid_frames": int(counts.sum()),
                "bin_counts": counts.tolist(),
                "bin_proportions": proportions.tolist(),
                "cdf_at_cuts": proportions.cumsum()[:-1].tolist(),
            }
        )
    loads = np.array(loads)
    ideal = loads.sum(axis=0) / n_splits
    active = (ideal > 0) & (weights > 0)
    relative = loads[:, active] / ideal[active] - 1
    objective = float(np.mean((relative**2 * weights[active]).sum(axis=1) / weights[active].sum()))
    cdf = np.array([item["cdf_at_cuts"] for item in folds])
    gap = np.abs(cdf - global_cdf)
    bin_counts = np.array([item["bin_counts"] for item in folds])
    support = []
    for column, mass in enumerate(global_histogram):
        contributions = np.array([vector[column] for vector in vectors.values()])
        contributors = int(np.count_nonzero(contributions))
        support.append(
            {
                "bin": column,
                "valid_frames": int(mass),
                "contributing_groups": contributors,
                "folds_with_mass": int(np.count_nonzero(bin_counts[:, column])),
                "largest_group_fraction": float(contributions.max() / mass) if mass else None,
                "insufficient_groups_for_all_folds": bool(mass and contributors < n_splits),
            }
        )
    return {
        "objective": objective,
        "max_cdf_gap_at_cuts": float(gap.max()) if gap.size else 0.0,
        "mean_cdf_gap_at_cuts": float(gap.mean()) if gap.size else 0.0,
        "folds": folds,
        "bin_support": support,
    }
