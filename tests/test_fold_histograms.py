import numpy as np
import pytest

from ssl_probe.stats.folds import assignment_audit, group_balance_vectors, histogram


def test_cdf_bins_keep_ties_together_and_keep_negative_values():
    assert histogram(np.array([-2, 0, 1, 1, 2]), np.array([0, 1])).tolist() == [2, 2, 1]
    assert histogram(np.array([3, 3]), np.array([])).tolist() == [2]


def test_rare_bin_constraint_and_frame_mass_are_explicit():
    groups = ["a", "b", "c", "d"]
    counts = np.array([[90, 10], [100, 0], [100, 0], [100, 0]])
    vectors, weights = group_balance_vectors(groups, counts)
    report = assignment_audit(
        groups, counts, dict(zip(groups, range(4), strict=True)), 4, vectors, weights
    )
    assert report["bin_support"][1]["insufficient_groups_for_all_folds"]
    assert report["bin_support"][1]["contributing_groups"] == 1
    assert report["bin_support"][1]["largest_group_fraction"] == 1
    assert report["folds"][0]["cdf_at_cuts"] == pytest.approx([0.9])
    assert sum(fold["valid_frames"] for fold in report["folds"]) == 400
    assert np.sum(weights[:-2]) == pytest.approx(1)


def test_constant_target_has_a_valid_count_balance_objective():
    groups = ["a", "b"]
    counts = np.array([[10], [10]])
    vectors, weights = group_balance_vectors(groups, counts)
    report = assignment_audit(groups, counts, {"a": 0, "b": 1}, 2, vectors, weights)
    assert report["max_cdf_gap_at_cuts"] == 0
    assert report["objective"] == 0
