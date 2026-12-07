"""Exact serialized collisions and refinement statistics."""
from math import log2

import numpy as np


def group_rows(features):
    values = np.asarray(features, dtype="<f4").copy(order="C")
    if not np.isfinite(values).all():
        raise ValueError("Collision analysis requires finite vectors")
    values[values == 0] = 0
    serialized = values.view(np.dtype((np.void, values.shape[1] * 4))).ravel()
    return np.unique(serialized, return_inverse=True)[1]


def summarize(groups, y, class_count):
    counts = np.bincount(groups * class_count + y,
                         minlength=(groups.max() + 1) * class_count).reshape(-1, class_count)
    sizes = counts.sum(1)
    mixed = np.count_nonzero(counts, axis=1) > 1
    cross_label_pairs = int(((sizes ** 2 - (counts ** 2).sum(1)) // 2).sum())
    entropy = sum(int(count) * log2(int(size) / int(count))
                  for row, size in zip(counts, sizes) for count in row if count)
    ceiling = float(counts.max(1).sum() / len(y))
    return {"rows": len(y), "distinct": len(sizes), "colliding_groups": int((sizes > 1).sum()),
            "mixed_groups": int(mixed.sum()), "rows_in_mixed_groups": int(sizes[mixed].sum()),
            "mean_group_size": float(sizes.mean()), "max_group_size": int(sizes.max()),
            "empirical_accuracy_ceiling": ceiling, "empirical_error_floor": 1 - ceiling,
            "empirical_entropy_bits": entropy / len(y), "mixed_label_pairs": cross_label_pairs}


def refinement(previous, current):
    mapping = {}
    for coarse, fine in zip(previous, current):
        if mapping.setdefault(fine, coarse) != coarse:
            raise ValueError("Cumulative features merged distinct prior groups")
    return len(set(zip(previous, current))) - len(np.unique(previous))
