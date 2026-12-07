"""Known-answer source edits generated from a parser-independent specification."""
from collections import defaultdict
import json
from pathlib import Path

from annotation_audit import PROTOCOL, extractor_events
from deltacode.pbs import ROOT, atomic_json, file_digest

# Each entry specifies the source lines containing an added or removed observation.
# Line numbers are relative to the marked insertion point and start at zero.
TEMPLATES = {
    "python": {
        "module": "def g(flag):\n    pass\n{edit}",
        "body": "def g(flag):\n    pass\n{edit}",
        "statement": "def f():\n    pass\n\ndef g(flag):\n    pass\n{edit}",
        "loop": "def g(flag):\n    while flag:\n        pass\n{edit}",
        "return": "    return {value}\n",
        "function": "def f():\n    pass\n",
        "call": "    f()\n",
        "branch": "    if flag:\n        pass\n",
        "break": "        break\n",
        "continue": "        continue\n",
    },
    "java": {
        "module": "class Fixture {{\n    static void g(boolean flag) {{}}\n{edit}}}\n",
        "body": "class Fixture {{\n    static Object g(boolean flag) {{\n{edit}    }}\n}}\n",
        "statement": "class Fixture {{\n    static void f() {{}}\n    static void g(boolean flag) {{\n{edit}    }}\n}}\n",
        "loop": "class Fixture {{\n    static void g(boolean flag) {{\n        while (flag) {{\n{edit}        }}\n    }}\n}}\n",
        "return": "        return {value};\n",
        "function": "    static void f() {{}}\n",
        "call": "        f();\n",
        "branch": "        if (flag) {{}}\n",
        "break": "            break;\n",
        "continue": "            continue;\n",
    },
    "c": {
        "module": "void g(int flag) {{}}\n{edit}",
        "body": "int g(int flag) {{\n{edit}}}\n",
        "statement": "void f(void) {{}}\nvoid g(int flag) {{\n{edit}}}\n",
        "string_body": "const char *g(int flag) {{\n{edit}}}\n",
        "loop": "void g(int flag) {{\n    while (flag) {{\n{edit}    }}\n}}\n",
        "return": "    return {value};\n",
        "function": "void f(void) {{}}\n",
        "call": "    f();\n",
        "branch": "    if (flag) {{}}\n",
        "break": "        break;\n",
        "continue": "        continue;\n",
    },
}
TEMPLATES["cpp"] = TEMPLATES["c"]


def fixtures():
    values = {
        "python": {"number": ("1", "2"), "string": ('"ab"', '"cd"'), "boolean": ("True", "False")},
        "java": {"number": ("1", "2"), "string": ('"ab"', '"cd"'), "boolean": ("true", "false")},
        "c": {"number": ("1", "2"), "string": ('"ab"', '"cd"')},
        "cpp": {"number": ("1", "2"), "string": ('"ab"', '"cd"'), "boolean": ("true", "false")},
    }
    for language, template in TEMPLATES.items():
        for family, context in (("call", "statement"), ("branch", "statement"), ("function", "module"),
                                ("break", "loop"), ("continue", "loop")):
            yield language, family, template[context], "", template[family].format(), (), (family,)
        for family, (before, after) in values[language].items():
            body = template.get("string_body", template["body"]) if family == "string" else template["body"]
            yield (language, family, body, template["return"].format(value=before),
                   template["return"].format(value=after), (family,), (family,))
        whitespace = template["return"].format(value="1")
        yield language, "whitespace", template["body"], whitespace, "\n" + whitespace, (), ()


def run():
    families = json.loads(PROTOCOL.read_text())["families"]
    rows = []
    for language, name, context, old, new, old_labels, new_labels in fixtures():
        line = context[:context.index("{edit}")].count("\n") + 1
        before, after = (context.format(edit=value) for value in (old, new))
        for reverse in (False, True):
            values = (after, before) if reverse else (before, after)
            labels = (new_labels, old_labels) if reverse else (old_labels, new_labels)
            oracle = {(side, family, line) for side, group in zip(("before", "after"), labels, strict=True)
                      for family in group}
            case = {"language": language, "before": values[0], "after": values[1]}
            events = extractor_events(case, families)
            rows.append({
                **case, "template": name, "reversed": reverse,
                "oracle": sorted(oracle), "extractor": sorted(events) if events is not None else None,
                "matched": len(oracle & events) if events is not None else None,
            })
    populations = defaultdict(list)
    for row in rows:
        populations["all"].append(row)
        populations[row["language"]].append(row)
    summary = {}
    for language, cases in populations.items():
        matched = sum(row["matched"] or 0 for row in cases)
        predicted = sum(len(row["extractor"] or []) for row in cases)
        expected = sum(len(row["oracle"]) for row in cases)
        summary[language] = {
            "renderings": len(cases),
            "unavailable": sum(row["extractor"] is None for row in cases),
            "exact_cases": sum(row["extractor"] == row["oracle"] for row in cases),
            "precision": matched / predicted if predicted else None,
            "recall": matched / expected if expected else None,
        }
    output = ROOT / "results/annotation_audit"
    output.mkdir(exist_ok=True)
    atomic_json(output / "synthetic_oracle.json", {
        "scope": "known-answer syntax and literal edits; reverse renderings are paired controls",
        "oracle_sha256": file_digest(Path(__file__)), "rubric_sha256": file_digest(PROTOCOL),
        "extractor_sha256": file_digest(ROOT / "src/deltacode/representation.py"),
        "summary": summary, "rows": rows,
    })
    print(json.dumps(summary))


if __name__ == "__main__":
    run()
