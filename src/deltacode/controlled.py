"""Known-answer observability checks on authored arithmetic examples."""
from dataclasses import asdict
import json

from .pbs import ROOT, atomic_json
from .quixbugs import write_csv
from .representation import LANGUAGES, local_vector, represent

CASES = {
    "parenthesization": ("x - y", "(x - y)", "restricted_preservation", (4, 1), 3, 3),
    "operand_order": ("x - y", "y - x", "witnessed_difference", (4, 1), 3, -3),
    "operator_replacement": ("x - y", "x + y", "witnessed_difference", (4, 1), 3, 5),
    "literal_replacement": ("x - 1", "x - 2", "witnessed_difference", (4, 1), 3, 2),
}
TEMPLATES = {
    "python": "def calculate(x, y):\n    return EXPR\n",
    "java": "class Test { static int calculate(int x, int y) { return EXPR; } }",
    "c": "int calculate(int x, int y) { return EXPR; }",
    "cpp": "int calculate(int x, int y) { return EXPR; }",
}


def run():
    path = ROOT / "results/controlled"
    path.mkdir(parents=True, exist_ok=True)
    summaries, cases = [], []
    for language in LANGUAGES:
        for name, (before, after, label, inputs, old_output, new_output) in CASES.items():
            old = TEMPLATES[language].replace("EXPR", before)
            new = TEMPLATES[language].replace("EXPR", after)
            evidence = represent(old, new, language)
            local = local_vector(evidence["events"])
            summaries.append(dict(language=language, case=name, label=label,
                                  signed_l1=sum(abs(v) for v in evidence["signed"].values()),
                                  local_l1=sum(local.values()), witness_input=str(inputs),
                                  before_output=old_output, after_output=new_output))
            cases.append({"language": language, "case": name, "before": old, "after": new,
                          "label": label, "inputs": inputs, "before_output": old_output,
                          "after_output": new_output, "signed": evidence["signed"], "local": local,
                          "events": [{**event, "old": [asdict(item) for item in event["old"]],
                                      "new": [asdict(item) for item in event["new"]]}
                                     for event in evidence["events"]]})
    collisions = []
    for language in LANGUAGES:
        pairs = {case["case"]: case for case in cases if case["language"] == language}
        cosmetic, behavioral = pairs["parenthesization"], pairs["operand_order"]
        assert cosmetic["signed"] == behavioral["signed"] and cosmetic["local"] == behavioral["local"]
        collisions.append(dict(language=language, first_case=cosmetic["case"], second_case=behavioral["case"],
                               first_label=cosmetic["label"], second_label=behavioral["label"],
                               representation="signed_and_local"))
    write_csv(path / "robustness.csv", summaries)
    write_csv(path / "collisions.csv", collisions)
    atomic_json(path / "casebook.json", cases)


if __name__ == "__main__":
    run()
