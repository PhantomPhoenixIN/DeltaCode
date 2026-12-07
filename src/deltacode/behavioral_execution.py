"""Execute repository-authored arithmetic fixtures in four language runtimes."""
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .behavioral_probe import CASES
from .controlled import TEMPLATES
from .pbs import ROOT, atomic_json, file_digest
from .representation import KINDS, LANGUAGES, local_vector, represent


def command(args, directory):
    return subprocess.run(args, cwd=directory, text=True, capture_output=True,
                          timeout=30, check=True).stdout


def expression_program(language, expressions, domain):
    if language == "python":
        functions = [f"lambda x, y: {expr}" for expr in expressions]
        return ("fixture.py", "functions = [" + ", ".join(functions) + "]\n"
                f"for f in functions:\n    for x, y in {domain!r}:\n        print(f(x, y))\n")
    branches = "\n".join(f"case {i}: return {expr};" for i, expr in enumerate(expressions))
    body = (
        f"for (int i = 0; i < {len(expressions)}; ++i) "
        "for (int x = -8; x <= 8; ++x) for (int y = -8; y <= 8; ++y) "
    )
    if language == "java":
        return ("Fixture.java",
                "class Fixture { static int run(int i, int x, int y) { switch (i) {\n"
                + branches + "\ndefault: throw new IllegalArgumentException(); } }\n"
                "public static void main(String[] args) { " + body + "System.out.println(run(i,x,y)); } }\n")
    return (f"fixture.{language}", "#include <stdio.h>\n"
            "int run(int i, int x, int y) { switch (i) {\n" + branches
            + "\ndefault: return 0; } }\nint main(void) { " + body + 'printf("%d\\n", run(i,x,y)); }\n')


def execute(language, expressions, expected, domain):
    filename, source = expression_program(language, expressions, domain)
    with TemporaryDirectory(prefix="deltacode-behavior-") as temporary:
        path = Path(temporary)
        (path / filename).write_text(source)
        if language == "python":
            args = [sys.executable, "-I", filename]
        elif language == "java":
            command(["javac", filename], temporary)
            args = ["java", "-cp", ".", "Fixture"]
        else:
            compiler, standard = ("gcc", "c11") if language == "c" else ("g++", "c++17")
            command([compiler, f"-std={standard}", "-O0", filename, "-o", "fixture"], temporary)
            args = ["./fixture"]
        values = np.array([int(value) for value in command(args, temporary).splitlines()])
    if values.size != expected.size or not np.array_equal(values.reshape(expected.shape), expected):
        raise ValueError(f"{language} runtime disagrees with the independent arithmetic oracle")
    return values.reshape(expected.shape)


def compare(rows):
    labels = np.array([row["changed"] for row in rows])
    case_ids = np.array([row["case"] for row in rows])
    methods = ("directional", "symmetric", "syntax")
    predictions = {method: np.empty(len(rows)) for method in methods}
    for method in methods:
        matrix = np.array([row[method] for row in rows])
        for case in sorted(set(case_ids)):
            test = case_ids == case
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1200))
            model.fit(matrix[~test], labels[~test])
            predictions[method][test] = model.predict_proba(matrix[test])[:, 1]
    # Language renderings of one edit share one label and form one evaluation unit.
    pooled = {}
    for method, prediction in predictions.items():
        for row, value in zip(rows, prediction, strict=True):
            row.setdefault("held_out_predictions", {})[method] = float(value)
        case_scores = [np.mean(prediction[case_ids == case]) for case in sorted(set(case_ids))]
        case_labels = [int(labels[case_ids == case][0]) for case in sorted(set(case_ids))]
        pooled[method] = float(roc_auc_score(case_labels, case_scores))
    return pooled


def run():
    domain = list(product(range(-8, 9), repeat=2))
    expressions = [expr for _, old, new, _, _ in CASES for expr in (old, new)]
    expected = np.array([[evaluate(*inputs) for inputs in domain]
                         for _, _, _, old, new in CASES for evaluate in (old, new)])
    rows = []
    for language in LANGUAGES:
        results = execute(language, expressions, expected, domain)
        for offset, (name, old, new, _, _) in enumerate(CASES):
            before, after = (TEMPLATES[language].replace("EXPR", value) for value in (old, new))
            evidence = represent(before, after, language)
            signed = list(evidence["signed"].values())
            local = list(local_vector(evidence["events"]).values())
            diff = results[2 * offset] != results[2 * offset + 1]
            witness = int(np.flatnonzero(diff)[0]) if diff.any() else None
            n = len(signed)
            rows.append({
                "case": name, "language": language, "changed": int(diff.any()),
                "differing_inputs": int(diff.sum()),
                "first_witness": None if witness is None else {
                    "input": domain[witness],
                    "before": int(results[2 * offset, witness]),
                    "after": int(results[2 * offset + 1, witness]),
                },
                "directional": signed + local,
                "symmetric": [abs(value) for value in signed]
                             + [a + b for a, b in zip(local[:n], local[n:], strict=True)],
                "syntax": [abs(evidence["signed"][key]) for key in KINDS],
            })
        print(f"verified fixtures={len(CASES)} language={language} inputs={len(domain)}", flush=True)
    scores = compare(rows)
    version_commands = (("gcc", "--version"), ("g++", "--version"),
                        ("javac", "-version"), ("java", "-version"))
    versions = {}
    for args in version_commands:
        result = subprocess.run(args, cwd=ROOT, text=True, capture_output=True,
                                timeout=10, check=True)
        versions[args[0]] = (result.stdout or result.stderr).strip().splitlines()[0]
    versions["python"] = sys.version.splitlines()[0]
    output = ROOT / "results/behavioral_probe/executable_evaluation.json"
    atomic_json(output, {
        "scope": "authored finite-domain cases, grouped leave-one-edit-out",
        "inputs_per_case_side": len(domain), "case_groups": len(CASES), "renderings": len(rows),
        "code_sha256": file_digest(Path(__file__)),
        "fixtures_sha256": file_digest(ROOT / "src/deltacode/behavioral_probe.py"),
        "toolchains": versions,
        "roc_auc": scores, "rows": rows,
    })
    print(json.dumps({"output": str(output), "roc_auc": scores}))


if __name__ == "__main__":
    run()
