import numpy as np

from deltacode.codenet_confirm import bootstrap, partitions


def test_partitions_keep_groups_intact():
    groups = np.repeat([f"g{i}" for i in range(100)], 2)
    parts = partitions(42, groups)
    assert sum(map(len, parts)) == len(groups)
    assert all(not set(groups[a]) & set(groups[b]) for i, a in enumerate(parts) for b in parts[i+1:])


def test_paired_bootstrap_is_zero_for_identical_predictions():
    y = np.asarray([0, 1, 1, 2, 2, 4])
    result = bootstrap(42, y, y, y, np.asarray(["a", "a", "a", "b", "b", "c"]))
    assert result["replicates"] == 2000
    assert result["lower_95"] == result["upper_95"] == result["delta_macro_f1"] == 0


def test_patch_source_requires_context_and_tracks_complete_file():
    from deltacode.apr_sources import apply, changes
    import pytest

    edits = changes("--- a/A.java\n+++ b/A.java\n@@ -2 +2 @@\n-    int n = 1;\n+    int n = 2;\n")
    old = "class A {\n    int n = 1;\n}\n"
    assert apply(old, edits["A.java"]) == old.replace("1", "2")
    with pytest.raises(ValueError, match="context"):
        apply(old.replace("1", "3"), edits["A.java"])
