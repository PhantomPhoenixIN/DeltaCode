#!/usr/bin/env python3
"""Report extractor structural events inside byte-identical Java class suffixes.

This post-annotation text-anchor diagnostic does not import or execute an
extractor, score annotation accuracy, or establish semantic equivalence.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


# Capture starts at `public`, excluding indentation. This is an explicit textual
# declaration heuristic, not a Java parser or comment/string preprocessor.
PUBLIC_CLASS_RE = re.compile(
    r"^[\t ]*(public[\t ]+(?:(?:abstract|final|strictfp|sealed|non-sealed)"
    r"[\t ]+)*class[\t ]+[A-Za-z_$][A-Za-z0-9_$]*\b)",
    re.MULTILINE,
)
STRUCTURAL = ("structural_role_added", "structural_role_removed")


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def read_jsonl(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    by_id = {}
    for row in rows:
        case_id = row["case_id"]
        if case_id in by_id:
            raise ValueError(f"Duplicate case_id: {case_id}")
        by_id[case_id] = row
    return rows, by_id, {"path": str(path.resolve()), "sha256": sha256(raw), "row_count": len(rows)}


def suffix_info(source):
    raw = source.encode("utf-8")
    match = PUBLIC_CLASS_RE.search(source)
    if match is None:
        return raw, None, {
            "source_sha256": sha256(raw),
            "source_bytes": len(raw),
            "declaration_text": None,
            "suffix_start_byte": None,
            "suffix_bytes": None,
            "suffix_sha256": None,
        }
    start = len(source[:match.start(1)].encode("utf-8"))
    suffix = raw[start:]
    return raw, start, {
        "source_sha256": sha256(raw),
        "source_bytes": len(raw),
        "declaration_text": match.group(1),
        "suffix_start_byte": start,
        "suffix_bytes": len(suffix),
        "suffix_sha256": sha256(suffix),
    }


def valid_span(span, length):
    return (
        isinstance(span, list)
        and len(span) == 2
        and all(type(n) is int for n in span)
        and 0 <= span[0] < span[1] <= length
    )


def diagnose(sources, predictions):
    cases = []
    for source in sources:
        if source["language"].lower() != "java":
            continue
        case_id = source["case_id"]
        if case_id not in predictions:
            raise ValueError(f"Missing extractor case: {case_id}")
        events = predictions[case_id]["events"]
        raw, starts, endpoints = {}, {}, {}
        for side in ("before", "after"):
            raw[side], starts[side], endpoints[side] = suffix_info(source[side])
        exclusions = []
        for side in ("before", "after"):
            if starts[side] is None:
                exclusions.append(f"no_public_class_declaration_{side}")
        identical = None
        if not exclusions:
            identical = raw["before"][starts["before"]:] == raw["after"][starts["after"]:]
            if not identical:
                exclusions.append("class_suffixes_not_byte_identical")
        eligible = not exclusions
        counts = Counter({category: 0 for category in STRUCTURAL})
        anchored = Counter({category: 0 for category in STRUCTURAL})
        skipped = Counter()
        findings = []
        for index, event in enumerate(events):
            category = event["category"]
            if category not in STRUCTURAL:
                continue
            counts[category] += 1
            if not eligible:
                skipped["case_ineligible"] += 1
                continue
            side = "after" if category == "structural_role_added" else "before"
            other = "before" if side == "after" else "after"
            span = event.get(side + "_span")
            if event.get(other + "_span") is not None:
                skipped["structural_event_has_nonnull_opposite_endpoint"] += 1
                continue
            if not valid_span(span, len(raw[side])):
                skipped["invalid_existing_endpoint_span"] += 1
                continue
            if span[0] < starts[side]:
                skipped["existing_endpoint_not_entirely_inside_suffix"] += 1
                continue
            offset = starts[other] - starts[side]
            counterpart = [span[0] + offset, span[1] + offset]
            assert valid_span(counterpart, len(raw[other]))
            original_bytes = raw[side][span[0]:span[1]]
            counterpart_bytes = raw[other][counterpart[0]:counterpart[1]]
            assert original_bytes == counterpart_bytes
            # Refuse byte spans that do not bound complete UTF-8 characters.
            text = original_bytes.decode("utf-8")
            counterpart_text = counterpart_bytes.decode("utf-8")
            findings.append({
                "extractor_event_index": index,
                "category": category,
                "extractor_before_span": event.get("before_span"),
                "extractor_after_span": event.get("after_span"),
                "existing_endpoint": side,
                "existing_span": span,
                "counterpart_endpoint": other,
                "counterpart_span": counterpart,
                "suffix_relative_span": [span[0] - starts[side], span[1] - starts[side]],
                "text": text,
                "counterpart_text": counterpart_text,
                "text_sha256": sha256(original_bytes),
                "counterpart_byte_identical": True,
            })
            anchored[category] += 1
        assert sum(counts.values()) == sum(anchored.values()) + sum(skipped.values())
        cases.append({
            "case_id": case_id,
            "eligible": eligible,
            "exclusions": exclusions,
            "suffixes_byte_identical": identical,
            "endpoints": endpoints,
            "extractor_total_events": len(events),
            "extractor_structural_event_counts": dict(counts),
            "anchored_event_counts": dict(anchored),
            "skipped_structural_event_counts_by_reason": dict(sorted(skipped.items())),
            "findings": findings,
        })
    return cases


def main():
    revision = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=revision / "annotation/agent_audit/blinded_cases.jsonl")
    parser.add_argument("--events", type=Path, default=revision / "annotation/private/extractor_events.jsonl")
    parser.add_argument("--output", type=Path, default=revision / "results/next_revision/agent_audit/java_anchor_corroboration.json")
    args = parser.parse_args()
    sources, _, source_digest = read_jsonl(args.sources)
    _, predictions, event_digest = read_jsonl(args.events)
    cases = diagnose(sources, predictions)
    if len(cases) != 10:
        raise ValueError(f"Expected all 10 selected Java pairs; found {len(cases)}")
    report = {
        "diagnostic": "post_annotation_java_unchanged_class_suffix_text_anchor",
        "purpose": "Syntactic unchanged-body anchors expose structural-event path sensitivity; not annotation accuracy validation or a full role-reference oracle.",
        "limitations": [
            "Byte-identical class suffixes do not prove semantic equivalence; import or declaration changes outside the suffix may affect behavior.",
            "The explicit line-anchored regex is a textual declaration heuristic, not Java parsing; comments and strings are not preprocessed.",
            "Each exported structural event is counted separately, including nested and duplicate spans; findings are not unique edit counts.",
            "Only events entirely contained in eligible suffixes are mapped; excluded cases and other categories are not assessed.",
        ],
        "declaration_regex": PUBLIC_CLASS_RE.pattern,
        "declaration_regex_flags": ["MULTILINE"],
        "span_convention": "zero-based, end-exclusive UTF-8 bytes; suffix begins at captured public keyword",
        "counterpart_mapping": "opposite suffix start + existing span offset from its suffix start",
        "inputs": {"selected_source_packet": source_digest, "private_extractor_events": event_digest},
        "reproduce_from_repository_root": "python final_revision/next_revision/agent_java_anchor.py",
        "summary": {
            "java_pair_count": len(cases),
            "eligible_pair_count": sum(c["eligible"] for c in cases),
            "excluded_pair_count": sum(not c["eligible"] for c in cases),
            "pairs_with_findings": sum(bool(c["findings"]) for c in cases),
            "anchored_event_counts": {category: sum(c["anchored_event_counts"][category] for c in cases) for category in STRUCTURAL},
            "anchored_event_count": sum(len(c["findings"]) for c in cases),
        },
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
