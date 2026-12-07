import pytest

from deltacode.representation import represent, local_vector


@pytest.mark.parametrize(("language", "source"), [
    ("python", "def f(x):\n    return x + 1\n"),
    ("c", "int f(int x) { return x + 1; }"),
    ("cpp", "int f(int x) { return x + 1; }"),
    ("java", "class T { int f(int x) { return x + 1; } }"),
])
def test_operator_change_and_reversal(language, source):
    changed = source.replace("+", "*")
    forward = represent(source, changed, language)
    reverse = represent(changed, source, language)
    assert forward["signed"]["add"] == -1
    assert forward["signed"]["multiply"] == 1
    assert forward["signed"] == {key: -value for key, value in reverse["signed"].items()}
    assert forward["relative"] == {key: -value for key, value in reverse["relative"].items()}
    old, new = (local_vector(result["events"]) for result in (forward, reverse))
    assert old["old_add"] == new["new_add"] == 1
    assert old["new_multiply"] == new["old_multiply"] == 1
    assert all(not value for value in represent(source, source, language)["signed"].values())


def test_compensating_literal_changes_and_unavailable():
    before = "def f():\n    return 1 + 2\n"
    after = before.replace("1", "3").replace("2", "4")
    result = represent(before, after, "python")
    assert not any(result["signed"].values())
    assert local_vector(result["events"])["old_number"] == 2
    assert represent("def :", after, "python")["signed"] is None
    assert represent(before, after, "unsupported")["signed"] is None


def test_multifile_compensating_changes_and_unavailable_aggregation():
    from deltacode.multifile import FileChange, represent_patch
    first = FileChange("f.py", "python", "def f():\n    return 1\n", None)
    second = FileChange("g.py", "python", None, "def g():\n    return 1\n")
    result = represent_patch([first, second])
    assert result["signed"]["return"] == 0
    assert result["local"]["old_return"] == result["local"]["new_return"] == 1
    assert [file["change_type"] for file in result["files"]] == ["deletion", "addition"]
    third = FileChange("bad.py", "python", "def :", "x=2")
    unavailable = represent_patch([first, second, third])
    assert unavailable["signed"] is None
    assert len(unavailable["files"]) == 3
