import pytest

from deltacode.extension_v1.features import RELATIONAL, argument_dependencies, extract


@pytest.mark.parametrize("language,pattern", [
    ("python", "def f(x,y):\n    return {}\n"),
    ("c", "int f(int x,int y) {{ return {}; }}"),
    ("cpp", "int f(int x,int y) {{ return {}; }}"),
    ("java", "class C {{ int f(int x,int y) {{ return {}; }} }}"),
])
def test_ordered_operand_roles(language, pattern):
    before = pattern.format("x-y")
    reversed_edit = extract(before, pattern.format("y-x"), language, include_events=True)
    parenthesized = extract(before, pattern.format("(x-y)"), language)
    feature = RELATIONAL.index("ordered_subtraction_or_comparison_swap")
    assert reversed_edit["relational"][feature] == 1
    assert parenthesized["relational"][feature] == 0
    assert parenthesized["l0"] != extract(before, before, language)["l0"]
    assert reversed_edit["events"]


def test_threshold_index_and_call_roles():
    old = "def f(x,a,i):\n    if x < 10:\n        return a[i]\n"
    new = "def f(x,a,i):\n    if x <= 11:\n        return a[i+1]\n"
    active = dict(zip(RELATIONAL, extract(old, new, "python")["relational"]))
    assert active["numeric_threshold_change"]
    assert active["operator_substitution"]
    assert active["index_change"]
    swap = extract("f(a,b)", "f(b,a)", "python")
    assert swap["relational"][RELATIONAL.index("argument_swap")] == 1


def test_restricted_dependencies_and_parse_availability():
    assert argument_dependencies("def f(x,y):\n z=x+2\n return z\n") == {0}
    assert argument_dependencies("def f(x,y):\n z=y+2\n return z\n") == {1}
    assert argument_dependencies("def f(x):\n return obj.f(x)\n") is None
    assert extract("def :", "def :", "python")["reason"] == "parse_error"
    empty = extract("", "", "python")
    assert empty["available"] and empty["dependency_status"] == "unavailable"
    assert not any(empty["relational"])


def test_alpha_renaming_preserves_operand_swap_flags():
    original = extract("return x-y", "return y-x", "python")
    renamed = extract("return a-b", "return b-a", "python")
    assert original["relational"] == renamed["relational"]
