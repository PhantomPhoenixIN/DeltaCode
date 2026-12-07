"""Run a blinded, resumable two-model annotation audit."""
import csv
import hashlib
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from deltacode.pbs import ROOT, atomic_json, file_digest

PROTOCOL = ROOT / "configs/experiments/annotation_audit.json"
SAMPLE = ROOT / "data/processed/annotation_sample.csv"
OUTPUT = ROOT / "results/annotation_audit"


def load_sample(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def source_lines(case, side):
    return case[side].split("\n")


def payload(case):
    return {
        "language": case["language"],
        **{side: dict(enumerate(source_lines(case, side), 1)) for side in ("before", "after")},
    }


def validate(label, case, families):
    if not isinstance(label, dict) or set(label) != {"abstain", "reason", "events"}:
        raise ValueError("Expected abstain, reason and events")
    if type(label["abstain"]) is not bool or not isinstance(label["reason"], str):
        raise ValueError("Invalid abstention fields")
    if not isinstance(label["events"], list):
        raise ValueError("Expected an event list")
    if label["abstain"] and (label["events"] or not label["reason"].strip()):
        raise ValueError("An abstention must have a reason and no events")
    keys = set()
    for event in label["events"]:
        if not isinstance(event, dict) or set(event) != {"side", "family", "line", "quote"}:
            raise ValueError("Invalid event fields")
        side, family, line, quote = (event[key] for key in ("side", "family", "line", "quote"))
        if (side not in ("before", "after") or not isinstance(family, str)
                or family not in families or type(line) is not int):
            raise ValueError("Invalid event side, family or line")
        lines = source_lines(case, side)
        if not (1 <= line <= len(lines) and isinstance(quote, str) and quote.strip()
                and quote in lines[line - 1]):
            raise ValueError("Quote does not match the cited source line")
        key = side, family, line
        if key in keys:
            raise ValueError("Duplicate event")
        keys.add(key)
    return keys


def request_label(endpoint, api_key, model, prompt, case, families):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = {
        "model": model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload(case), ensure_ascii=False)},
        ],
    }
    request = Request(endpoint + "/chat/completions", json.dumps(body).encode(), headers)
    for attempt in range(3):
        try:
            with urlopen(request, timeout=180) as response:
                result = json.load(response)
            if result["model"] != model:
                raise RuntimeError(f"Endpoint returned {result['model']!r} for pinned model {model!r}")
            label = json.loads(result["choices"][0]["message"]["content"])
            validate(label, case, families)
            return {"model": model, "response_id": result.get("id"), "label": label}
        except HTTPError as error:
            if attempt == 2 or (error.code != 429 and error.code < 500):
                raise
        except (URLError, TimeoutError, ValueError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


def extractor_events(case, families):
    from deltacode.representation import represent

    representation = represent(case["before"], case["after"], case["language"])
    if not representation["available"]:
        return None
    source = {side: case[side].encode("utf-8") for side in ("before", "after")}
    return {
        (side, observation.kind, source[side].count(b"\n", 0, observation.region[0]) + 1)
        for event in representation["events"]
        for side, field in (("before", "old"), ("after", "new"))
        for observation in event[field]
        if observation.kind in families
    }


def score(records):
    scored = [row for row in records if row["status"] == "scored"]
    matched = sum(row["matched"] for row in scored)
    predicted = sum(len(row["extractor"]) for row in scored)
    reference = sum(len(row["reference"]) for row in scored)
    return {
        "cases": len(records),
        "model_abstentions": sum(row["status"] == "abstained" for row in records),
        "model_disagreements": sum(row["status"] == "disagreed" for row in records),
        "extractor_unavailable": sum(row["extractor"] is None for row in records),
        "scored_cases": len(scored),
        "matched": matched,
        "consensus_unsupported_events": sum(len(row["unsupported"]) for row in records),
        "extractor_events": predicted,
        "reference_events": reference,
        "precision_against_model_consensus": matched / predicted if predicted else None,
        "recall_against_model_consensus": matched / reference if reference else None,
    }


def evaluate(cases, labels, families):
    records = []
    for case, pair in zip(cases, labels, strict=True):
        first, second = (validate(entry["label"], case, families) for entry in pair)
        unsupported = {event for event in first & second if event[1] == "unsupported"}
        first = {event for event in first if event[1] != "unsupported"}
        second = {event for event in second if event[1] != "unsupported"}
        prediction = extractor_events(case, families)
        if any(entry["label"]["abstain"] for entry in pair):
            status = "abstained"
        elif first != second:
            status = "disagreed"
        elif prediction is None:
            status = "extractor_unavailable"
        else:
            status = "scored"
        records.append({
            "case": case["review_id"], "language": case["language"], "status": status,
            "annotations": pair, "extractor": sorted(prediction) if prediction is not None else None,
            "unsupported": sorted(unsupported),
            "reference": sorted(first) if status == "scored" else None,
            "matched": len(first & prediction) if status == "scored" else None,
        })
    return records


def run():
    endpoint = os.environ.get("DELTACODE_ANNOTATION_ENDPOINT", "").rstrip("/")
    models = os.environ.get("DELTACODE_ANNOTATION_MODELS", "").split(",")
    if not endpoint or len(models) != 2 or not all(models) or len(set(models)) != 2:
        raise SystemExit("Set DELTACODE_ANNOTATION_ENDPOINT and DELTACODE_ANNOTATION_MODELS "
                         "to an API base URL and two distinct pinned model IDs.")
    protocol = json.loads(PROTOCOL.read_text())
    families = protocol["families"]
    prompt = protocol["prompt"] + "\n" + json.dumps(families)
    sample_hash = file_digest(SAMPLE)
    if sample_hash != protocol["sample_sha256"]:
        raise ValueError("Annotation sample differs from the frozen protocol")
    cases = load_sample(SAMPLE)
    if len(cases) != 200 or len({case["review_id"] for case in cases}) != 200:
        raise ValueError("Expected 200 distinct frozen cases")
    provenance = {
        "protocol_sha256": file_digest(PROTOCOL), "sample_sha256": sample_hash,
        "endpoint": endpoint, "models": models, "annotation_source": "two_language_models",
        "human_annotators": 0,
    }
    fingerprint = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    directory = OUTPUT / fingerprint
    directory.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("DELTACODE_ANNOTATION_API_KEY")
    all_labels = []
    for index, case in enumerate(cases):
        pair = []
        for rater, model in enumerate(models):
            path = directory / f"{index:03d}.{rater}.json"
            if path.exists():
                entry = json.loads(path.read_text())
                if entry["model"] != model:
                    raise ValueError(f"Invalid cached model for {path}")
                validate(entry["label"], case, families)
            else:
                entry = request_label(endpoint, key, model, prompt, case, families)
                atomic_json(path, entry)
            pair.append(entry)
        all_labels.append(pair)
    records = evaluate(cases, all_labels, families)
    report = {
        **provenance,
        "extractor_sha256": file_digest(ROOT / "src/deltacode/representation.py"),
        "overall": score(records),
        "by_language": {language: score([row for row in records if row["language"] == language])
                        for language in sorted({row["language"] for row in records})},
        "case_results": records,
    }
    atomic_json(directory / "evaluation.json", report)
    print(directory / "evaluation.json")


if __name__ == "__main__":
    run()
