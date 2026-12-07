"""Acquire pinned upstream HumanEval-X files and audit aligned parser eligibility."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from urllib.request import urlopen

from deltacode.extension_v1.features import parser_for
from deltacode.pbs import ROOT, atomic_json, file_digest

REVISION = "2838420b7b4492cf3d16bce5320e26e65960c9e2"
BASE = f"https://raw.githubusercontent.com/zai-org/CodeGeeX/{REVISION}/codegeex/benchmark/humaneval-x"
OUTPUT = ROOT / "content/datasets/humaneval_x" / REVISION


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    receipt = OUTPUT / "source_receipt.json"
    previous = json.loads(receipt.read_text())["files"] if receipt.exists() else {}
    files, by_language = {}, {}
    for language in ("cpp", "java", "python"):
        name = f"humaneval_{language}.jsonl.gz"
        path = OUTPUT / name
        url = f"{BASE}/{language}/data/{name}"
        latest = previous.get(language)
        if not latest or not path.exists() or file_digest(path) != latest["sha256"]:
            with urlopen(url, timeout=45) as response:
                payload = response.read()
            temporary = path.with_suffix(".partial")
            temporary.write_bytes(payload)
            temporary.replace(path)
        programs, exclusions = {}, Counter()
        with gzip.open(path, "rt") as handle:
            for line in handle:
                row = json.loads(line)
                problem = int(row["task_id"].partition("/")[2])
                if problem in programs:
                    raise ValueError(f"Repeated {language} identifier {problem}")
                code = row.get("declaration", row["prompt"]) + row["canonical_solution"]
                parsed = not parser_for(language).parse(code.encode()).root_node.has_error
                programs[problem] = parsed
                if not parsed:
                    exclusions["parse_error"] += 1
        by_language[language] = programs
        files[language] = {"url": url, "sha256": file_digest(path), "rows": len(programs),
                           "parseable": sum(programs.values()), "exclusions": dict(exclusions)}
    problems = set.intersection(*(set(rows) for rows in by_language.values()))
    eligible = [problem for problem in sorted(problems) if all(rows[problem] for rows in by_language.values())]
    report = {"source": "https://github.com/zai-org/CodeGeeX/tree/" + REVISION,
              "revision": REVISION, "acquired_utc": datetime.now(timezone.utc).isoformat(),
              "files": files, "aligned_task_ids": len(problems), "eligible_parse_intersection": len(eligible),
              "aligned_eligible_ids": eligible, "outcome": "parser eligibility only",
              "license_validation": "confirm benchmark-specific redistribution terms before bundling source"}
    atomic_json(receipt, report)
    atomic_json(ROOT / "reports/humaneval_x_manifest.json", report)


if __name__ == "__main__":
    main()
