"""Static SWE-bench candidate reconstruction and generator/task holdouts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import functools
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .apr_sources import HUNK, apply
from .codenet import Groups, SEEDS
from .codenet_confirm import partitions
from .multifile import FileChange, represent_patch
from .pbs import ROOT, atomic_json
from .quixbugs import sha, write_csv

DATA = ROOT / "content/datasets/swe_verified"
CACHE = ROOT / "cache/swe_lomo"
OUT = Path(os.environ.get("DELTACODE_SWE_OUT", ROOT / "results/swe_lomo"))
SNAPSHOT_RETRY = "snapshot_retryable_"


def retryable(row):
    reason = row.get("exclusion", "")
    return reason.startswith((SNAPSHOT_RETRY, "snapshot_unavailable_"))


def path_of(line):
    path = PurePosixPath(line[4:].strip())
    if path.parts[:1] not in (("a",), ("b",)) or ".." in path.parts:
        raise ValueError("unsupported_file_change")
    path = PurePosixPath(*path.parts[1:])
    if path.suffix != ".py" or any(part in {"test", "tests"} for part in path.parts):
        raise ValueError("nonproduction_python_path")
    if path.name.startswith("test_") or path.name.endswith("_test.py"):
        raise ValueError("nonproduction_python_path")
    return str(path)


def parse_patch(text):
    records = {}
    current = None
    lines = text.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(("Binary files", "rename from", "rename to", "new file mode", "deleted file mode")):
            raise ValueError("unsupported_file_change")
        if line.startswith("--- ") and i+1 < len(lines) and lines[i+1].startswith("+++ "):
            old, new = path_of(line), path_of(lines[i+1])
            if old != new or old in records:
                raise ValueError("unsupported_file_change")
            current = records.setdefault(old, [])
            i += 2
            continue
        match = HUNK.match(line)
        if not match:
            i += 1
            continue
        if current is None:
            raise ValueError("hunk_without_path")
        start, before, _, after = match.groups()
        removed, added = int(before or 1), int(after or 1)
        old_count = removed
        i += 1
        body = []
        while removed or added:
            if i >= len(lines) or lines[i][:1] not in {" ", "-", "+"}:
                raise ValueError("truncated_hunk")
            part = lines[i]
            removed -= part[0] != "+"
            added -= part[0] != "-"
            if min(removed, added) < 0:
                raise ValueError("invalid_hunk_counts")
            body.append(part)
            i += 1
            if i < len(lines) and lines[i].startswith("\\ No newline"):
                body[-1] = body[-1].rstrip("\n\r")
                i += 1
        current.append((int(start), old_count, body))
    if not records or any(not edits for edits in records.values()):
        raise ValueError("missing_patch_evidence")
    return records


@functools.lru_cache(maxsize=128)
def source(repo, revision, path):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("invalid_source_coordinates")
    key = CACHE / (sha("|".join((repo, revision, path))) + ".source")
    if key.exists():
        return key.read_text()
    url = f"https://raw.githubusercontent.com/{repo}/{revision}/{quote(path)}"
    error = None
    for _ in range(3):
        try:
            with urlopen(url, timeout=15) as stream:
                text = stream.read(2_000_001).decode("utf-8")
            if len(text) > 2_000_000:
                raise ValueError("file_size_limit")
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=CACHE, delete=False) as temporary:
                temporary.write(text)
            Path(temporary.name).replace(key)
            return text
        except (HTTPError, TimeoutError, OSError) as err:
            error = err
            if getattr(err, "code", None) == 404:
                break
    if isinstance(error, HTTPError) and error.code == 404:
        raise ValueError("snapshot_not_found")
    raise ValueError(f"{SNAPSHOT_RETRY}{type(error).__name__}")


def extract(item):
    family, task, repo, revision, patch, label = item
    info = dict(family=family, task=task, repo=repo, label=int(label))
    marker = CACHE / (sha(family + task + sha(patch) + revision) + ".json")
    if marker.exists():
        previous = json.loads(marker.read_text())
        if not retryable(previous):
            return previous
    try:
        parsed = parse_patch(patch)
        if sum(len(hunks) for hunks in parsed.values()) > 50:
            raise ValueError("patch_size_limit")
        files = []
        for path, edits in sorted(parsed.items()):
            old = source(repo, revision, path)
            new = apply(old, edits)
            files.append(FileChange(path, "python", old, new))
        evidence = represent_patch(files)
        if not evidence["available"]:
            raise ValueError("unavailable_parse")
        info.update(before_hashes=[sha(file.before) for file in files],
                    after_hashes=[sha(file.after) for file in files],
                    vector=list(evidence["signed"].values()) + list(evidence["local"].values()),
                    size=[len(files), sum(len(file.before)+len(file.after) for file in files)])
    except (ValueError, OSError, UnicodeError) as error:
        info["exclusion"] = str(error)
    if not retryable(info):
        atomic_json(marker, info)
    return info


def collect():
    tasks = {row["instance_id"]: row for row in pq.read_table(DATA / "verified.parquet", columns=[
        "instance_id", "repo", "base_commit"]).to_pylist()}
    candidates = []
    for family in ("openai", "anthropic", "meta"):
        outcome = json.loads((DATA / f"{family}.json").read_text())
        eligible = set(outcome["applied"]) & set(outcome["with_logs"])
        for field in ("test_errored", "test_timeout", "install_fail", "reset_failed"):
            eligible -= set(outcome[field])
        positives = set(outcome["resolved"])
        seen = set()
        for line in (DATA / f"{family}.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            task = row["instance_id"]
            if task not in eligible:
                continue
            if task in seen:
                raise ValueError(f"Multiple submitted predictions for {family} {task}")
            seen.add(task)
            metadata = tasks[task]
            candidate = row.get("model_patch")
            if candidate:
                candidates.append((family, task, metadata["repo"], metadata["base_commit"],
                                   candidate, task in positives))
    return candidates


def group_candidates(rows):
    graph = Groups()
    endpoint, keys = {}, {}
    for row in rows:
        for checksum in row["before_hashes"] + row["after_hashes"]:
            graph.union(row["task"], endpoint.setdefault(checksum, row["task"]))
        forward = tuple(sorted(zip(row["before_hashes"], row["after_hashes"])))
        reverse = tuple(sorted((b, a) for a, b in forward))
        keys.setdefault(min(forward, reverse), []).append(row)
    # Cross-family duplicates receive no arbitrary generator identity.
    unique = [items[0] for items in keys.values() if len(items) == 1]
    return unique, np.array([graph.find(row["task"]) for row in unique])


def training(rows):
    unique, groups = group_candidates(rows)
    labels = np.array([row["label"] for row in unique])
    families = np.array([row["family"] for row in unique])
    x = np.array([row["vector"] for row in unique])
    designs = {"full": x, "signed": x[:, :45],
               "absolute": np.abs(x[:, :45]), "length": np.array([row["size"] for row in unique])}
    metric_rows, predictions = [], []
    for seed in SEEDS:
        train, _, test = partitions(seed, groups)
        for family in sorted(set(families)):
            for protocol, i, j in (
                ("unseen_family_and_task", train[families[train] != family], test[families[test] == family]),
                ("family_only", np.where(families != family)[0], np.where(families == family)[0]),
            ):
                if min(len(i), len(j)) < 10 or min(len(set(labels[i])), len(set(labels[j]))) < 2:
                    continue
                if protocol == "unseen_family_and_task":
                    assert not set(groups[i]) & set(groups[j])
                for name, design in designs.items():
                    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
                    model.fit(design[i], labels[i])
                    scores = model.predict_proba(design[j])[:, 1]
                    metric_rows.append(dict(seed=seed, family=family, protocol=protocol, method=name,
                                            train=len(i), test=len(j), prevalence=labels[j].mean(),
                                            average_precision=average_precision_score(labels[j], scores),
                                            roc_auc=roc_auc_score(labels[j], scores),
                                            brier=brier_score_loss(labels[j], scores)))
                    predictions.extend(dict(seed=seed, family=family, protocol=protocol, method=name,
                                            task=unique[k]["task"], group=groups[k],
                                            label=int(labels[k]), score=p) for k, p in zip(j, scores))
    return metric_rows, predictions, len(unique)


def run():
    CACHE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    items = collect()
    workers = int(os.getenv("DELTACODE_SWE_WORKERS", "6"))
    print(f"examined={len(items)} workers={workers} cache={CACHE} out={OUT}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        result = []
        for index, row in enumerate(pool.map(extract, items)):
            result.append(row)
            if index % 50 == 0:
                print(f"recovered {index+1}/{len(items)}", flush=True)
    excluded = [row for row in result if "exclusion" in row]
    good = [row for row in result if "exclusion" not in row]
    if excluded:
        write_csv(OUT / "exclusions.csv", excluded)
    atomic_json(OUT / "coverage.json", {
        "reconstructed": len(good), "examined": len(items),
        "retryable_snapshot_failures": sum(retryable(row) for row in excluded),
        "eligible_by_family": dict(Counter(row["family"] for row in good))})
    if any(retryable(row) for row in excluded):
        raise ValueError("Snapshot transport failures remain. Cached successful candidates can be reused.")
    if not good:
        raise ValueError("No reconstructed recorded-outcome candidates")
    metrics, predictions, unique = training(good)
    if not metrics:
        raise ValueError("No generator split meets outcome support")
    write_csv(OUT / "metrics.csv", metrics)
    write_csv(OUT / "predictions.csv", predictions)
    atomic_json(OUT / "evaluation.json", {"comparisons": len(metrics), "unique": unique})
    print(f"RUN_STATUS=SUCCESS path={OUT / 'evaluation.json'}", flush=True)


if __name__ == "__main__":
    run()
