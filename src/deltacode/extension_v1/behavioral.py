"""Repeat and expand the trusted authored arithmetic benchmark."""
from itertools import product
import os
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deltacode.behavioral_execution import execute
from deltacode.behavioral_probe import CASES
from deltacode.controlled import TEMPLATES
from deltacode.pbs import ROOT, atomic_json, file_digest
from deltacode.representation import LANGUAGES, local_vector, represent
from .cohort import OUT
from .features import extract

# These are static, repository-authored expressions. The oracle functions are
# separately specified, and no collected benchmark code is executed here.
EXTRA = [
    ("distribute_product", "(x+y)*2", "x*2+y*2", lambda x, y: 2*(x+y), lambda x, y: 2*(x+y)),
    ("double_negation", "-(-x)", "x", lambda x, y: x, lambda x, y: x),
    ("subtract_self", "x-x", "0", lambda x, y: 0, lambda x, y: 0),
    ("comparison_dual", "x < y", "y > x", lambda x, y: int(x < y), lambda x, y: int(x < y)),
    ("strict_inclusive", "x < y", "x <= y", lambda x, y: int(x < y), lambda x, y: int(x <= y)),
    ("equality_polarity", "x == y", "x != y", lambda x, y: int(x == y), lambda x, y: int(x != y)),
    ("multiply_by_zero", "x*y", "x*0", lambda x, y: x*y, lambda x, y: 0),
    ("absolute_argument_shift", "(x-y)*(x-y)", "(x+y)*(x+y)", lambda x, y: (x-y)**2, lambda x, y: (x+y)**2),
    ("quadratic_expansion", "(x+y)*(x+y)", "x*x+2*x*y+y*y", lambda x, y: (x+y)**2, lambda x, y: (x+y)**2),
    ("boolean_gate", "(x>0) {AND} (y>0)", "(x>0) {OR} (y>0)",
     lambda x, y: int(min(x, y)>0), lambda x, y: int(max(x, y)>0)),
]


def render(expression, language):
    conjunction, disjunction = ("and", "or") if language == "python" else ("&&", "||")
    return expression.replace("{AND}", conjunction).replace("{OR}", disjunction)


def integral(expression, language):
    # Comparisons are integer-valued in C and C++. Java requires an explicit
    # conversion of boolean expressions for the common integer output harness.
    if language == "java" and any(symbol in expression for symbol in ("<", ">", "==", "!=")):
        return f"(({expression}) ? 1 : 0)"
    if language == "python" and any(symbol in expression for symbol in ("<", ">", "==", "!=")):
        return f"int({expression})"
    return expression


def run():
    started = time.monotonic()
    inputs = list(product(range(-8, 9), repeat=2))
    cases = CASES + EXTRA
    expected = np.array([[oracle(*pair) for pair in inputs] for _, _, _, a, b in cases for oracle in (a, b)])
    rows = []
    for language in LANGUAGES:
        expressions = [integral(render(text, language), language) for _, a, b, _, _ in cases for text in (a, b)]
        observed = execute(language, expressions, expected, inputs)
        for i, (name, _, _, _, _) in enumerate(cases):
            before, after = [TEMPLATES[language].replace("EXPR", expression) for expression in expressions[i*2:i*2+2]]
            evidence = represent(before, after, language)
            refined = extract(before, after, language)
            if not refined["available"] or not evidence["available"]:
                raise ValueError(f"Unexpected unavailable fixture {language}/{name}")
            signed = list(evidence["signed"].values())
            local = list(local_vector(evidence["events"]).values())
            legacy = signed + list(evidence["relative"].values()) + local
            differences = np.flatnonzero(observed[2*i] != observed[2*i+1])
            witness = (None if not len(differences) else {"input": inputs[int(differences[0])],
                       "before": int(observed[2*i, differences[0]]), "after": int(observed[2*i+1, differences[0]])})
            rows.append({"template": name, "language": language, "before": before, "after": after,
                         "changed": bool(len(differences)), "differing_inputs": len(differences), "witness": witness,
                         "legacy": legacy, "relational": legacy + refined["relational"],
                         "dependency": legacy + refined["relational"] + refined["dependency"]})
    groups = np.array([r["template"] for r in rows])
    labels = np.array([r["changed"] for r in rows])
    names = sorted(set(groups))
    auc = {}
    for method in ("legacy", "relational", "dependency"):
        X = np.array([row[method] for row in rows])
        scores = []
        truths = []
        for template in names:
            mask = groups == template
            classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000, random_state=42))
            classifier.fit(X[~mask], labels[~mask])
            prediction = classifier.predict_proba(X[mask])[:, 1]
            scores.append(float(prediction.mean()))
            truths.append(bool(labels[mask][0]))
            for row, score in zip((r for r in rows if r["template"] == template), prediction):
                row.setdefault("prediction", {})[method] = float(score)
        auc[method] = float(roc_auc_score(truths, scores))
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "behavioral.json", {"templates": len(cases), "renderings": len(rows),
              "inputs_per_side": len(inputs), "auc": auc, "rows": rows,
              "config_sha256": file_digest(ROOT / "configs/extension_v1/behavioral.json"),
              "extractor_sha256": file_digest(Path(__file__).with_name("features.py")),
              "fixture_and_runner_sha256": file_digest(Path(__file__)),
              "python": sys.version, "pbs_job": os.getenv("PBS_JOBID"),
              "wall_seconds": time.monotonic() - started})


if __name__ == "__main__":
    run()
