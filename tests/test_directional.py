import importlib.util
from pathlib import Path

import numpy as np

from deltacode.extension_v1.collisions import group_rows, refinement
from deltacode.representation import local_vector, represent

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("extension_v2_direction_grid",
    ROOT / "scripts/extension_v2_direction_grid.py")
grid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grid)


def vector(before, after):
    evidence = represent(before, after, "python")
    return [*evidence["signed"].values(), *evidence["relative"].values(),
            *local_vector(evidence["events"]).values()]


def test_directional_controls_preserve_or_refine_signed_partition():
    original = "def f(x):\n return x + 1\n"
    changed = "def f(x):\n return x * 2\n"
    literal = "def f(x):\n return x + 3\n"
    cohort = np.array([vector(original, changed), vector(changed, original),
                       vector(original, literal), vector(original, original)], dtype=np.float32)
    observed = grid.designs(cohort, np.ones((len(cohort), 3)), 42)
    signed = cohort[:, :45]
    pos, neg = np.split(observed["signed_channels"], 2, axis=1)
    np.testing.assert_array_equal(pos - neg, signed)
    np.testing.assert_array_equal(pos[0], neg[1])
    np.testing.assert_array_equal(observed["relative_absolute"][0], observed["relative_absolute"][1])
    np.testing.assert_array_equal(observed["relative_signed"][0], -observed["relative_signed"][1])
    assert refinement(group_rows(signed), group_rows(observed["signed_channels"])) == 0
    assert refinement(group_rows(signed), group_rows(observed["gross_channels"])) == 1
