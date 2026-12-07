"""Execute and evaluate independently specified, repository-authored edit cases."""

from collections import defaultdict
from itertools import product
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             log_loss, roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import OUT, write_table
from deltacode.controlled import TEMPLATES
from deltacode.extension_v1.features import extract
from deltacode.pbs import atomic_json, file_digest
from deltacode.representation import LANGUAGES, local_vector, represent

# Before/after expectations are written separately from the source snippets.
BASE = (
    ("subtract_order", "x-y", "y-x", lambda x,y:x-y, lambda x,y:y-x),
    ("addition_order", "x+y", "y+x", lambda x,y:x+y, lambda x,y:x+y),
    ("multiply_order", "x*y", "y*x", lambda x,y:x*y, lambda x,y:x*y),
    ("operator", "x-y", "x+y", lambda x,y:x-y, lambda x,y:x+y),
    ("offset", "x+1", "x+2", lambda x,y:x+1, lambda x,y:x+2),
    ("precedence", "(x+y)*y", "x+y*y", lambda x,y:y*(x+y), lambda x,y:x+y**2),
    ("parentheses", "x-y", "(x-y)", lambda x,y:x-y, lambda x,y:x-y),
    ("distribute", "3*(x-y)", "3*x-3*y", lambda x,y:3*(x-y), lambda x,y:3*(x-y)),
    ("factoring", "x*x-y*y", "(x-y)*(x+y)", lambda x,y:x*x-y*y, lambda x,y:x*x-y*y),
    ("negation", "-(-x)", "x", lambda x,y:x, lambda x,y:x),
    ("reflect", "x-y", "-(x-y)", lambda x,y:x-y, lambda x,y:y-x),
    ("comparison_dual", "{if:x<y:1:0}", "{if:y>x:1:0}", lambda x,y:int(x<y), lambda x,y:int(x<y)),
    ("inclusive_boundary", "{if:x<y:1:0}", "{if:x<=y:1:0}", lambda x,y:int(x<y), lambda x,y:int(x<=y)),
    ("threshold", "{if:x<1:y:x}", "{if:x<2:y:x}", lambda x,y:y if x<=0 else x, lambda x,y:y if x<=1 else x),
    ("equality", "{if:x==y:1:0}", "{if:x!=y:1:0}", lambda x,y:int(x==y), lambda x,y:int(x!=y)),
    ("boolean_gate", "{if:x>0 AND y>0:1:0}", "{if:x>0 OR y>0:1:0}",
     lambda x,y:int(min(x,y)>0), lambda x,y:int(max(x,y)>0)),
    ("boolean_order", "{if:x>0 AND y>0:1:0}", "{if:y>0 AND x>0:1:0}",
     lambda x,y:int(min(x,y)>0), lambda x,y:int(min(x,y)>0)),
    ("branch_exchange", "{if:x>0:x:y}", "{if:x>0:y:x}", lambda x,y:x if x>0 else y, lambda x,y:y if x>0 else x),
    ("branch_complement", "{if:x>0:x:y}", "{if:x<=0:y:x}", lambda x,y:x if x>0 else y, lambda x,y:x if x>0 else y),
    ("min_max", "{if:x<y:x:y}", "{if:x<y:y:x}", min, max),
    ("argument_order", "mix(x,y)", "mix(y,x)", lambda x,y:2*x+y, lambda x,y:2*y+x),
    ("index", "lookup(x,y,0)", "lookup(x,y,1)", lambda x,y:x, lambda x,y:y),
    ("index_equivalent", "lookup(x,y,1)", "lookup(x,y,0+1)", lambda x,y:y, lambda x,y:y),
    ("loop_initialization", "sum_to(x,y,0,1)", "sum_to(x,y,1,1)",
     lambda x,y:sum(y+i for i in range(0,abs(x))), lambda x,y:sum(y+i for i in range(1,abs(x)))),
    ("loop_increment", "sum_to(x,y,0,1)", "sum_to(x,y,0,2)",
     lambda x,y:sum(y+i for i in range(0,abs(x))), lambda x,y:sum(y+i for i in range(0,abs(x),2))),
    ("loop_termination", "sum_to(x,y,0,1)", "sum_to(x+1,y,0,1)",
     lambda x,y:sum(y+i for i in range(abs(x))), lambda x,y:sum(y+i for i in range(abs(x+1)))),
)
CONTEXT = (
    ("direct", "{}", lambda v,x,y:v),
    ("negated", "-({})", lambda v,x,y:-v),
    ("offset_x", "x+({})", lambda v,x,y:x+v),
    ("offset_y", "({})-y", lambda v,x,y:v-y),
    ("weighted", "2*({})+x", lambda v,x,y:2*v+x),
    ("square", "({})*({})", lambda v,x,y:v*v),
    ("positive_guard", "{if:x>0:{}:y}", lambda v,x,y:v if x>0 else y),
    ("negative_guard", "{if:y<0:x:{}}", lambda v,x,y:x if y<0 else v),
    ("as_argument", "mix(y,({}))", lambda v,x,y:2*y+v),
    ("first_index", "lookup(({}),y,0)", lambda v,x,y:v),
    ("nested_difference", "x-(y-({}))", lambda v,x,y:x-y+v),
    ("scaled_difference", "3*(y-({}))", lambda v,x,y:3*(y-v)),
)
CONDITIONAL = re.compile(r"\{if:([^{}:]+):([^{}:]+):([^{}:]+)\}")
TOKEN = re.compile(r"\w+|[^\w\s]")
HELPER = """
int mix(int x,int y) { return 2*x+y; }
int lookup(int x,int y,int i) { int a[] = {x,y}; return a[i]; }
int sum_to(int x,int y,int first,int step) {
    int cap = x<0 ? -x:x, sum=0;
    for (int i=first;i<cap;i+=step) sum+=y+i;
    return sum;
}
"""
JAVA_HELPER = HELPER.replace("int mix", "static int mix").replace("int lookup", "static int lookup").replace("int sum_to", "static int sum_to").replace("int a[]", "int[] a")
PYTHON_HELPER = """
def mix(x,y): return 2*x+y
def lookup(x,y,i): return [x,y][i]
def sum_to(x,y,first,step):
    total=0
    for i in range(first,abs(x),step): total+=y+i
    return total
"""


def render(base, context, language):
    def translate(fragment):
        if language == "python":
            fragment = CONDITIONAL.sub(lambda m: f"(({m[2]}) if ({m[1]}) else ({m[3]}))", fragment)
        else:
            fragment = CONDITIONAL.sub(lambda m: f"(({m[1]}) ? ({m[2]}) : ({m[3]}))", fragment)
        if "{if:" in fragment:
            raise ValueError("Unrecognized conditional expression")
        return fragment.replace(" AND ", " and " if language == "python" else " && ").replace(
            " OR ", " or " if language == "python" else " || ")
    return translate(context.replace("{}", "__VALUE__")).replace("__VALUE__", f"({translate(base)})")


def limited_run(args, path):
    def limit():
        resource.setrlimit(resource.RLIMIT_CPU, (35, 38))
        resource.setrlimit(resource.RLIMIT_FSIZE, (80_000_000, 80_000_000))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    command = ["unshare", "--user", "--map-root-user", "--net", "--", *args]
    result = subprocess.run(command, cwd=path, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=60, check=False, preexec_fn=limit)
    if result.returncode:
        raise RuntimeError(f"{args[0]} run exited {result.returncode}: " +
                           (result.stderr or result.stdout)[-2200:].decode(errors="replace"))
    return result.stdout


def execute(language, expressions, domain):
    pairs = ",".join(f"{{{x},{y}}}" for x,y in domain)
    with TemporaryDirectory(prefix="deltacode-authored-") as tmp:
        path = Path(tmp)
        if language == "python":
            content = PYTHON_HELPER + "\nfunctions = [" + ",".join(f"lambda x,y: {e}" for e in expressions) + "]\n"
            content += f"for f in functions:\n for x,y in {domain!r}: print(f(x,y))\n"
            (path / "case.py").write_text(content)
            command = [sys.executable, "-I", "case.py"]
        elif language == "java":
            functions = "\n".join(f"static int f{i}(int x,int y) {{return {e};}}" for i,e in enumerate(expressions))
            methods = ",".join(f"Cases::f{i}" for i in range(len(expressions)))
            content = "class Cases {" + JAVA_HELPER + functions + "interface F { int run(int x,int y); }"
            content += f"public static void main(String[] a) {{ F[] f={{{methods}}}; int[][] inputs={{{pairs}}};"
            content += " var result=new StringBuilder(); for(F g:f) for(int[] p:inputs) result.append(g.run(p[0],p[1])).append('\\n'); System.out.print(result); }}"
            (path / "Cases.java").write_text(content)
            compiler = Path(shutil.which("javac")).resolve()
            limited_run([str(compiler), "-J-Xmx512m", "Cases.java"], path)
            command = [str(compiler.with_name("java")), "-Xmx384m", "-cp", ".", "Cases"]
        else:
            functions = "\n".join(f"int f{i}(int x,int y) {{return {e};}}" for i,e in enumerate(expressions))
            methods = ",".join(f"f{i}" for i in range(len(expressions)))
            content = "#include <stdio.h>\n" + HELPER + functions + f"\nint main(void) {{ int inputs[][2]={{{pairs}}}; "
            content += f"int (*funcs[])(int,int)={{{methods}}}; for(int i=0;i<{len(expressions)};i++) "
            content += f"for(int j=0;j<{len(domain)};j++) printf(\"%d\\n\",funcs[i](inputs[j][0],inputs[j][1])); return 0;}}"
            filename = f"case.{language}"
            (path / filename).write_text(content)
            limited_run(["gcc" if language == "c" else "g++", "-O0", filename, "-o", "case"], path)
            command = ["./case"]
        result = np.fromstring(limited_run(command, path).decode(), sep=" ", dtype=np.int64)
        return result.reshape(len(expressions), len(domain))


def vectors(before, after, language):
    historic = represent(before, after, language)
    extension = extract(before, after, language)
    if not historic["available"] or not extension["available"]:
        raise ValueError("Authored parser failure")
    signed = list(historic["signed"].values())
    local = list(local_vector(historic["events"]).values())
    legacy = signed + list(historic["relative"].values()) + local
    l0 = extension["l0"]
    raw = extension["raw_ast"]
    l1 = l0 + extension["structure"] + list(map(abs, raw)) + list(map(abs, signed))
    l2 = l1 + legacy[:90]
    l3 = l2 + local + extension["context"]
    l4 = l3 + extension["relational"]
    l5 = l4 + extension["dependency"]
    return {"length": [len(historic["before_tokens"]), len(historic["after_tokens"]),
                       len(historic["after_tokens"]) - len(historic["before_tokens"])],
            "raw_ast": raw, "signed": signed, "legacy": legacy,
            "relational": legacy + extension["relational"], "l0": l0, "l1": l1, "l2": l2, "l3": l3, "l4": l4, "l5": l5}


def run_behavior():
    rng = np.random.default_rng(197)
    domain = list(product(range(-8,9), repeat=2)) + sorted({tuple(map(int, x)) for x in
             rng.integers(-32,33,size=(80,2)) if np.max(np.abs(x)) > 8}) + [(-100,100),(100,-100),(-100,-100),(100,100)]
    cases = [(family, context, old, new, a, b, wrap, oracle) for family,old,new,a,b in BASE for context,wrap,oracle in CONTEXT]
    expected = np.array([[oracle(f(x,y),x,y) for x,y in domain] for _,_,_,_,a,b,_,oracle in cases for f in (a,b)])
    rows = []
    for language in LANGUAGES:
        expressions = [render(e, wrap, language) for _,_,old,new,_,_,wrap,_ in cases for e in (old,new)]
        observed = execute(language, expressions, domain)
        if not np.array_equal(observed, expected):
            first = np.argwhere(observed != expected)[0].tolist()
            raise ValueError(f"Oracle disagreement: {language} at {first}")
        for k,(family,context,*_) in enumerate(cases):
            before, after = (TEMPLATES[language].replace("EXPR", expr) for expr in expressions[2*k:2*k+2])
            # Helpers are identical across endpoints and included for self-contained review.
            helper = PYTHON_HELPER if language == "python" else JAVA_HELPER if language == "java" else HELPER
            if language == "java":
                before = before.replace("class Test {", "class Test {" + helper)
                after = after.replace("class Test {", "class Test {" + helper)
            else:
                before, after = helper + before, helper + after
            different = np.flatnonzero(observed[2*k] != observed[2*k+1])
            witness = None if len(different) == 0 else {
                "input": domain[different[0]], "before": int(observed[2*k,different[0]]),
                "after": int(observed[2*k+1,different[0]])}
            rows.append({"template": f"{family}/{context}", "family": family, "context": context,
                         "language": language, "before": before, "after": after, "changed": witness is not None,
                         "witness": witness, "differing_inputs": len(different), "features": vectors(before, after, language)})
        print(f"{language}: {len(cases)} templates checked on {len(domain)} inputs per side", flush=True)
    return rows, domain


def evaluate(rows):
    families = np.array([row["family"] for row in rows])
    templates = np.array([row["template"] for row in rows])
    languages = np.array([row["language"] for row in rows])
    labels = np.array([int(row["changed"]) for row in rows])
    scores, predictions = [], []
    for design, groups in (("family_disjoint", families), ("template_disjoint", templates),
                           ("program_context_disjoint", np.array([row["context"] for row in rows]))):
        for method in rows[0]["features"]:
            X = np.array([row["features"][method] for row in rows])
            probabilities = np.empty(len(rows))
            for train, test in GroupKFold(5).split(X, labels, groups):
                model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=3000, tol=1e-4))
                model.fit(X[train], labels[train])
                probabilities[test] = model.predict_proba(X[test])[:, 1]
            per_template = defaultdict(list)
            for i,(template,probability) in enumerate(zip(templates, probabilities)):
                per_template[template].append(float(probability))
            first = {row["template"]: row for row in rows}
            y = np.array([int(first[t]["changed"]) for t in per_template])
            p = np.array([mean for mean in map(np.mean, per_template.values())])
            pred = p >= .5
            scores.append({"split":design,"arm":method,"templates":len(p),"positive":int(y.sum()),
                           "auc":roc_auc_score(y,p),"average_precision":average_precision_score(y,p),
                           "macro_f1":f1_score(y,pred,average="macro"),
                           "balanced_accuracy":balanced_accuracy_score(y,pred),
                           "brier":brier_score_loss(y,p),"log_loss":log_loss(y,p)})
            predictions.extend({"split":design,"arm":method,"template":t,"family":first[t]["family"],
                                "label":int(first[t]["changed"]),"probability":float(value)}
                               for t,value in zip(per_template,p))
    return scores,predictions


if __name__ == "__main__":
    if sys.argv[1:] == ["--reuse-fixtures"]:
        rows = json.loads((OUT / "behavior_fixtures.json").read_text())["rows"]
        if len(rows) != len(BASE) * len(CONTEXT) * len(LANGUAGES):
            raise ValueError("Archived authored fixture coverage differs")
    else:
        started = time.monotonic()
        rows, domain = run_behavior()
        atomic_json(OUT / "behavior_fixtures.json", {
            "rows": rows, "input_domain": domain, "templates":len(BASE)*len(CONTEXT), "families":len(BASE),
            "contexts":len(CONTEXT), "renderings":len(rows), "oracle_code_sha256":file_digest(Path(__file__)),
            "execution_seconds": time.monotonic()-started,
            "note": "Authored source only; network namespace and deterministic CPU/file limits; agreement on tested inputs only."})
    metrics, predictions = evaluate(rows)
    write_table(OUT / "behavior_metrics.csv", metrics)
    write_table(OUT / "behavior_predictions.csv", predictions)
