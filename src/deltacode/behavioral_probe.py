"""Reproducible finite-domain oracle for authored integer expression pairs."""
import itertools
import operator
from difflib import SequenceMatcher

from sklearn.metrics import roc_auc_score

from .controlled import TEMPLATES
from .pbs import ROOT, atomic_json
from .quixbugs import write_csv
from .representation import LANGUAGES, local_vector, represent

CASES = [
    ("parentheses", "x-y", "(x-y)", operator.sub, operator.sub),
    ("commutative_sum", "x+y", "y+x", operator.add, operator.add),
    ("commutative_product", "x*y", "y*x", operator.mul, operator.mul),
    ("neutral_insertion", "x-y", "x-y+0", operator.sub, operator.sub),
    ("multiplicative_neutral", "x+y", "(x+y)*1", operator.add, operator.add),
    ("constant_reassociation", "x+1+2", "x+2+1", lambda x,y: x+3, lambda x,y: x+3),
    ("subtract_order", "x-y", "y-x", operator.sub, lambda x,y: y-x),
    ("add_multiply", "x+y", "x*y", operator.add, operator.mul),
    ("difference_to_sum", "x-y", "x+y", operator.sub, operator.add),
    ("constant_boundary", "x-1", "x-2", lambda x,y: x-1, lambda x,y: x-2),
    ("dependency_redirect", "x+1", "y+1", lambda x,y: x+1, lambda x,y: y+1),
    ("remove_computation", "x*y+1", "x+1", lambda x,y: x*y+1, lambda x,y: x+1),
    ("regroup_subtraction", "(x-y)-1", "x-(y-1)", lambda x,y: x-y-1, lambda x,y: x-y+1),
    ("neutral_to_nonzero", "x+0", "x+1", lambda x,y: x, lambda x,y: x+1),
]


def run():
    path = ROOT / "results/behavioral_probe"
    path.mkdir(exist_ok=True)
    rows, summaries = [], []
    domain = list(itertools.product(range(-8, 9), repeat=2))
    for language in LANGUAGES:
        for label, old_form, new_form, old_eval, new_eval in CASES:
            before = TEMPLATES[language].replace("EXPR", old_form)
            after = TEMPLATES[language].replace("EXPR", new_form)
            observed = [entry for entry in domain if old_eval(*entry) != new_eval(*entry)]
            evidence = represent(before, after, language)
            assert evidence["available"]
            tokens = SequenceMatcher(None, evidence["before_tokens"], evidence["after_tokens"], autojunk=False)
            distance = sum(j-i+l-k for op,i,j,k,l in tokens.get_opcodes() if op != "equal")
            rows.append(dict(language=language, case=label, before=old_form, after=new_form,
                             changed=int(bool(observed)), witnesses=len(observed), domain=len(domain),
                             first_witness=str(observed[0]) if observed else "",
                             signed_l1=sum(abs(v) for v in evidence["signed"].values()),
                             local_l1=sum(local_vector(evidence["events"]).values()), token_changes=distance))
        selected = [row for row in rows if row["language"] == language]
        for method in ("signed_l1", "local_l1", "token_changes"):
            auc = roc_auc_score([row["changed"] for row in selected], [row[method] for row in selected])
            summaries.append(dict(language=language, method=method, roc_auc=auc, cases=len(selected)))
    write_csv(path / "witnesses.csv", rows)
    write_csv(path / "metrics.csv", summaries)
    atomic_json(path / "summary.json", {"cases": len(CASES), "renderings": len(rows), "inputs_per_case": len(domain)})


if __name__ == "__main__":
    run()
