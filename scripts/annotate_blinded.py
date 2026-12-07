"""Model-assisted annotations from source edits only, separate from extractor output."""
from collections import Counter
import csv
from difflib import SequenceMatcher
import json
import re

from deltacode.pbs import ROOT, atomic_json
from deltacode.quixbugs import write_csv

MANUAL = {
    "c-001": ("input_format,constant", "scanf conversion changes from floating-point to integer. Inspect the type of r before judging compatibility."),
    "c-002": ("import", "Removes the stdlib include and an empty line."),
    "c-005": ("syntax", "Removes the trailing comma from the nested initializer."),
    "c-010": ("loop_condition,constant", "Loop termination compares the scanf result with zero instead of EOF."),
    "c-015": ("assignment,dependency,constant", "Initial dp element is set to zero instead of the first input element."),
    "cpp-067": ("output_deletion", "Removes an output statement that streams b[3]."),
    "cpp-056": ("index,constant", "Sets element 1 rather than element 2."),
    "cpp-059": ("type", "Changes the swap temporary from int to long long."),
    "cpp-060": ("assignment,state_update", "Adds assignment to ans after incrementing count."),
    "cpp-061": ("guard_deletion", "Comments out an assertion guarding the left child."),
    "java-118": ("import_addition", "Adds the java.util.Scanner import."),
    "java-132": ("branch_addition,predicate,assignment,index", "Adds a conditional reassignment of idx using parallel array lookups."),
    "java-103": ("predicate,operand_order", "Reverses the positions of 48.00 and w while preserving the <= token. The boundary direction changes."),
    "java-105": ("constant", "Changes the configured span size from 3 to 200."),
    "java-107": ("type", "Declares r as double rather than int. The input call is unchanged."),
    "python-168": ("whitespace", "Removes a whitespace-only line."),
    "python-170": ("output_deletion", "Removes a call that prints ans."),
    "python-186": ("state_update_deletion,index", "Removes a mapping assignment based on the first key."),
    "python-154": ("predicate,shift_operand,constant", "Changes both right-shift counts from i to i+1 inside the equality predicate."),
    "python-159": ("predicate,dependency", "Replaces two equality checks involving i with a single check between a and b."),
}
TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|\x27(?:[^\x27\\]|\\.)*\x27|\w+|==|!=|>=|<=|&&|\|\||\+\+|--|[^\w\s]')
RULES = {
    "loop": r"\b(for|while|do)\b",
    "branch": r"\b(if|else|elif|switch|case)\b",
    "comparison_or_boolean": r"\b(and|or|not)\b|==|!=|>=|<=|&&|\|\|",
    "return": r"\breturn\b",
    "output": r"\b(print|printf|cout|println|puts)\b",
    "input": r"\b(input|cin|scanf|nextInt|nextDouble|readline)\b",
    "exception": r"\b(try|catch|throw|raise|except|finally|assert)\b",
    "import": r"\bimport\b|^\s*#include\b",
    "assignment_token": r"(?<![=><!])=(?!=)|\+\+|--",
    "possible_index_or_subscript": r"\[[^\]]*\]",
    "possible_callable": r"\w+\s*\(",
}


def families(deleted, inserted):
    if not any(line.strip() for line in (*deleted, *inserted)):
        return ["whitespace"]
    result = []
    for name, pattern in RULES.items():
        if any(re.search(pattern, line) for line in (*deleted, *inserted)):
            result.append(name)
    old, new = (Counter(TOKEN.findall("\n".join(lines))) for lines in (deleted, inserted))
    for name, predicate in {
        "literal_tokens": lambda value: value[0].isdigit() or value[0] in "\"'",
        "arithmetic_tokens": lambda value: value in {"+", "-", "*", "/", "%"},
        "identifier_tokens": lambda value: value.isidentifier(),
    }.items():
        if any(predicate(value) for value in set((old-new) | (new-old))):
            result.append(name)
    return result or ["unclassified_source_edit"]


def annotate(row):
    before, after = (row[side].splitlines() for side in ("before", "after"))
    evidence = []
    for op, a, b, c, d in SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        evidence.append({"change": op, "before_lines_1_based": list(range(a+1,b+1)),
                         "after_lines_1_based": list(range(c+1,d+1)),
                         "proposed_families": families(before[a:b], after[c:d])})
    manual = MANUAL.get(row["review_id"])
    draft = sorted({family for item in evidence for family in item["proposed_families"]})
    return {"review_id": row["review_id"], "language": row["language"],
            "review_provenance": "codex_source_review" if manual else "codex_rule_assisted_source_review",
            "changed_properties": manual[0] if manual else ",".join(draft or ["unchanged_text"]),
            "notes": manual[1] if manual else "Candidate categories are based on changed source lines.",
            "uncertainty": "Behavior and correctness unverified." if manual else
                           "Changed-line categories can include unchanged contextual statements. Runtime meaning is unresolved.",
            "spans": json.dumps(evidence, separators=(",", ":"))}


def run():
    path = ROOT / "data/processed"
    with (path / "annotation_sample.csv").open(newline="") as stream:
        result = [annotate(row) for row in csv.DictReader(stream)]
    if len(result) != 200 or len({row["review_id"] for row in result}) != 200:
        raise ValueError("Unexpected annotation sample population")
    write_csv(path / "model_assisted_annotations.csv", result)
    atomic_json(ROOT / "artifacts/model_annotation_status.json", {
        "cases": len(result), "direct_source_review": len(MANUAL),
        "rule_assisted_source_tags": len(result)-len(MANUAL),
        "independent_human_annotations": 0,
        "extractor_outputs_used": False,
        "dataset_labels_used": False,
    })


if __name__ == "__main__":
    run()
