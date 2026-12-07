"""CodeNet chronological pilot with grouped preprocessing and prediction export."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .pbs import ROOT, atomic_json
from .quixbugs import SCHEMA, sha, write_csv
from .representation import represent, local_vector
from .selection import CompactBasis

SOURCE = Path("/home/swaminathanj/LIV/content/dataset/Project_CodeNet")
LANG = {"Python": "python", "Java": "java", "C": "c", "C++": "cpp"}
SEEDS = (42, 123, 2026, 3407, 7777)
STATUS = {"Accepted", "Wrong Answer", "Compile Error", "Compilation Error"}


class Groups:
    def __init__(self):
        self.parent = {}

    def find(self, key):
        while key in self.parent:
            key = self.parent[key]
        return key

    def union(self, a, b):
        major, minor = sorted((self.find(a), self.find(b)))
        if major != minor:
            self.parent[minor] = major


def chronological(path):
    users = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["language"] in LANG and row["user_id"] and row["date"].isdigit():
                users[row["user_id"], row["language"]].append(row)
    for trajectory in users.values():
        trajectory.sort(key=lambda x: int(x["date"]))
        counts = Counter(row["date"] for row in trajectory)
        for first, second in zip(trajectory, trajectory[1:]):
            if counts[first["date"]] == counts[second["date"]] == 1:
                yield first, second


def endpoint(row):
    return SOURCE / "data" / row["problem_id"] / row["language"] / (
        row["submission_id"] + "." + row["filename_ext"]
    )


def masked_hash(tokens):
    return sha(json.dumps(["<name>" if re.fullmatch(r"[^\W\d]\w*", t) else t for t in tokens]))


def run():
    start = time.perf_counter()
    path = ROOT / "results/codenet_pilot"
    path.mkdir(parents=True, exist_ok=True)
    groups = Groups()
    known = SOURCE / "derived/duplicates/identical_problem_clusters"
    for line in known.read_text().splitlines():
        members = line.split(",")
        for member in members[1:]:
            groups.union(members[0], member)
    metadata = sorted((SOURCE / "metadata").glob("p[0-9]*.csv"), key=lambda p: sha(p.stem))[:30]
    inventory = []
    rows, designs, seen = [], defaultdict(list), {}
    counts = Counter()
    for problem in metadata:
        taken = 0
        for first, second in sorted(chronological(problem),
                                    key=lambda pair: sha(pair[0]["submission_id"] + pair[1]["submission_id"])):
            if taken == 120:
                break
            if {first["status"], second["status"]} - STATUS:
                counts["outcome_outside_pilot"] += 1
                continue
            try:
                before, after = endpoint(first).read_text(), endpoint(second).read_text()
            except (OSError, UnicodeError):
                counts["source_unavailable"] += 1
                continue
            if max(len(before), len(after)) > 20_000:
                counts["source_too_long"] += 1
                continue
            language = LANG[first["language"]]
            evidence = represent(before, after, language)
            if not evidence["available"]:
                counts["parse_unavailable"] += 1
                continue
            old_tokens, new_tokens = evidence["before_tokens"], evidence["after_tokens"]
            old_hash, new_hash = sha(before), sha(after)
            old_norm, new_norm = masked_hash(old_tokens), masked_hash(new_tokens)
            for checksum in (old_hash, new_hash, old_norm, new_norm):
                groups.union(problem.stem, seen.setdefault(checksum, problem.stem))
            label = first["status"] + " -> " + second["status"]
            identifier = first["submission_id"] + "/" + second["submission_id"]
            rows.append(dict(sample_id=identifier, original_record_id=identifier, dataset_id="codenet",
                             program_before=before, program_after=after, problem_id=problem.stem,
                             language_before=language, language_after=language,
                             author_group_id=first["user_id"], timestamp_before=first["date"],
                             timestamp_after=second["date"], source_hash_before=old_hash,
                             source_hash_after=new_hash, normalized_hash_before=old_norm,
                             normalized_hash_after=new_norm, pair_hash=sha(old_hash + new_hash),
                             label_type="judge_transition", label_value=label,
                             label_provenance="CodeNet metadata status columns",
                             label_confidence_category="observed_judge_status",
                             execution_available=False,
                             execution_result_before=first["status"], execution_result_after=second["status"],
                             source_url="https://github.com/IBM/Project_CodeNet"))
            signed = list(evidence["signed"].values())
            local = list(local_vector(evidence["events"]).values())
            relative = list(evidence["relative"].values())
            designs["full"].append(signed + relative + local)
            designs["compact"].append(signed + relative + local)
            designs["signed"].append(signed)
            designs["absolute"].append(np.abs(signed))
            designs["length"].append([len(old_tokens), len(new_tokens), len(new_tokens) - len(old_tokens)])
            taken += 1
        inventory.append({"problem": problem.stem, "eligible": taken})
    for row in rows:
        row["split_group_id"] = groups.find(row["problem_id"])
    labels = np.array([row["label_value"] for row in rows])
    partitions = np.array([row["split_group_id"] for row in rows])
    predictions, metrics, selections = [], [], []
    for seed in SEEDS:
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
                           .split(labels, groups=partitions))
        assert not set(partitions[train]) & set(partitions[test])
        for key in ("source_hash_before", "source_hash_after", "normalized_hash_before", "normalized_hash_after"):
            assert not {rows[i][key] for i in train} & {rows[i][key] for i in test}
        for method, design in designs.items():
            X = np.asarray(design)
            steps = [CompactBasis()] if method == "compact" else []
            model = make_pipeline(*steps, StandardScaler(),
                                  LogisticRegression(max_iter=2000, class_weight="balanced"))
            model.fit(X[train], labels[train])
            if method == "compact":
                names = (list(evidence["signed"]) +
                         ["relative_" + name for name in evidence["relative"]] +
                         list(local_vector(evidence["events"])))
                selections.extend(dict(seed=seed, feature=names[i], decision=decision,
                                       redundant_with=names[other] if other is not None else "")
                                  for i, decision, other in model[0].audit_)
            inferred = model.predict(X[test])
            metrics.append(dict(seed=seed, method=method, train=len(train), test=len(test),
                                groups=len(set(partitions[test])),
                                macro_f1=f1_score(labels[test], inferred, average="macro")))
            predictions.extend(dict(seed=seed, method=method, sample_id=rows[i]["sample_id"],
                                    group=partitions[i], label=labels[i], prediction=pred)
                               for i, pred in zip(test, inferred))
    write_csv(path / "metrics.csv", metrics)
    write_csv(path / "predictions.csv", predictions)
    write_csv(path / "selection.csv", selections)
    write_csv(path / "problems.csv", inventory)
    temp = path / "samples.partial"
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), temp)
    temp.replace(path / "samples.parquet")
    summary = {"rows": len(rows), "groups": len(set(partitions)), "seconds": time.perf_counter() - start,
               "counts": dict(counts), "languages": dict(Counter(row["language_before"] for row in rows)),
               "labels": dict(Counter(labels))}
    atomic_json(path / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    run()
