import numpy as np

from deltacode.extension_v1.collisions import group_rows, refinement, summarize


def test_signed_zero_and_nested_collision_refinement():
    a = np.array([[0.0], [-0.0], [1.0], [1.0]])
    b = np.c_[a, [0, 1, 2, 2]]
    y = np.array([0, 1, 0, 0])
    groups_a, groups_b = map(group_rows, (a, b))
    first = summarize(groups_a, y, 2)
    second = summarize(groups_b, y, 2)
    assert first["mixed_label_pairs"] == 1
    assert first["empirical_accuracy_ceiling"] == .75
    assert second["empirical_accuracy_ceiling"] == 1
    assert refinement(groups_a, groups_b) == 1
