#!/usr/bin/env python3
"""Corroborate selected Python operator predictions with independent AST matches.

This is a deliberately narrow, post-annotation check. It does not import or run
DeltaCode, execute submitted programs, or change the frozen annotations.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def statement_index(source):
    """Index complete statements with byte spans and lexical scope identities."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line.encode('utf-8')))
    statements = []
    scope_counts = Counter()

    def visit(node, scope):
        if isinstance(node, ast.stmt):
            statements.append({
                'span': [offsets[node.lineno - 1] + node.col_offset,
                         offsets[node.end_lineno - 1] + node.end_col_offset],
                'scope': scope,
                'node_type': type(node).__name__,
                'fingerprint': ast.dump(node, include_attributes=False),
            })
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            # Duplicate named scopes are not silently conflated.
            kind = 'class' if isinstance(node, ast.ClassDef) else 'function'
            scope = scope + ((kind, node.name),)
            scope_counts[scope] += 1
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, ())
    return statements, scope_counts


def containing(statements, span):
    if not (isinstance(span, list) and len(span) == 2
            and all(type(x) is int for x in span) and 0 <= span[0] < span[1]):
        return None, 'invalid_or_missing_prediction_span'
    candidates = [s for s in statements
                  if s['span'][0] <= span[0] and span[1] <= s['span'][1]]
    if not candidates:
        return None, 'no_containing_statement'
    candidates.sort(key=lambda s: s['span'][1] - s['span'][0])
    width = candidates[0]['span'][1] - candidates[0]['span'][0]
    if sum(s['span'][1] - s['span'][0] == width for s in candidates) != 1:
        return None, 'nonunique_innermost_containing_statement'
    return candidates[0], None


def evidence(statement, source):
    a, b = statement['span']
    return {
        'span': statement['span'], 'scope': statement['scope'],
        'node_type': statement['node_type'],
        'source': source.encode('utf-8')[a:b].decode('utf-8'),
        'ast_dump': statement['fingerprint'],
        'ast_dump_sha256': sha(statement['fingerprint'].encode('utf-8')),
    }


def check_prediction(case, event, ordinal, indexes):
    result = {'case_id': case['case_id'], 'prediction_event_index': ordinal,
              'prediction': event, 'corroborated_alignment_discrepancy': False,
              'exclusions': []}
    selected = {}
    for side in ('before', 'after'):
        span = event.get(side + '_span')
        raw = case[side].encode('utf-8')
        if isinstance(span, list) and len(span) == 2 and all(type(x) is int for x in span) and 0 <= span[0] < span[1] <= len(raw):
            try:
                result[side + '_prediction_source'] = raw[span[0]:span[1]].decode('utf-8')
            except UnicodeDecodeError:
                result['exclusions'].append(side + ': prediction span splits UTF-8 character')
        else:
            result['exclusions'].append(side + ': invalid prediction byte span')
        if indexes[side].get('parse_error'):
            result['exclusions'].append(side + ': AST parse unavailable')
            continue
        statement, error = containing(indexes[side]['statements'], span)
        if error:
            result['exclusions'].append(side + ': ' + error)
        else:
            selected[side] = statement
            result[side + '_containing_statement'] = evidence(statement, case[side])
    if len(selected) != 2 or result['exclusions']:
        return result
    before, after = selected['before'], selected['after']
    if before['scope'] != after['scope']:
        result['exclusions'].append('predicted containing statements have different lexical scopes')
    if before['fingerprint'] == after['fingerprint']:
        result['exclusions'].append('predicted pair already has identical statement ASTs; not a cross-pair')
    for side, opposite in (('before', 'after'), ('after', 'before')):
        statement = selected[side]
        scope = statement['scope']
        if any(indexes[s]['scope_counts'].get(scope, 0) != 1
               for s in ('before', 'after')) and scope:
            result['exclusions'].append(side + ': named lexical scope missing or duplicated')
        matches = {}
        for endpoint in ('before', 'after'):
            matches[endpoint] = [s for s in indexes[endpoint]['statements']
                                 if s['scope'] == scope and s['fingerprint'] == statement['fingerprint']]
        result[side + '_fingerprint_occurrences'] = {s: len(matches[s]) for s in matches}
        if any(len(matches[s]) != 1 for s in matches):
            result['exclusions'].append(side + ': statement AST not unique once in both endpoints in matching scope')
            continue
        counterpart = matches[opposite][0]
        result[side + '_independent_counterpart_in_' + opposite] = evidence(counterpart, case[opposite])
        result[side + '_counterpart_ast_equal'] = counterpart['fingerprint'] == statement['fingerprint']
        if counterpart['span'] == selected[opposite]['span']:
            result['exclusions'].append(side + ': independent counterpart is predicted opposite statement')
    result['corroborated_alignment_discrepancy'] = not result['exclusions']
    return result


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', type=Path, default=root / 'final_revision/annotation/agent_audit/blinded_cases.jsonl')
    parser.add_argument('--predictions', type=Path, default=root / 'final_revision/annotation/private/extractor_events.jsonl')
    parser.add_argument('--output', type=Path, default=root / 'final_revision/results/next_revision/agent_audit/alignment_corroboration.json')
    args = parser.parse_args()
    cases = [c for c in load_jsonl(args.packet) if c['language'] == 'python']
    assert len({c['case_id'] for c in cases}) == len(cases)
    predictions = {r['case_id']: r for r in load_jsonl(args.predictions)}
    results, coverage = [], []
    for case in cases:
        indexes = {}
        record = {'case_id': case['case_id'], 'source_sha256': {
            side: sha(case[side].encode('utf-8')) for side in ('before', 'after')}, 'parse_errors': {}}
        for side in ('before', 'after'):
            try:
                statements, counts = statement_index(case[side])
                indexes[side] = {'statements': statements, 'scope_counts': counts}
            except (SyntaxError, ValueError) as exc:
                # No Python 2 conversion or source repair is attempted.
                message = str(exc)
                indexes[side] = {'parse_error': message}
                record['parse_errors'][side] = message
        prediction_row = predictions.get(case['case_id'])
        record['prediction_row_available'] = prediction_row is not None
        events = prediction_row.get('events', []) if prediction_row else []
        selected = [(i, e) for i, e in enumerate(events) if e['category'] == 'operator_substitution']
        record['operator_substitution_predictions'] = len(selected)
        record['prediction_row_sha256'] = sha(json.dumps(prediction_row, sort_keys=True, separators=(',', ':')).encode()) if prediction_row else None
        coverage.append(record)
        results.extend(check_prediction(case, event, ordinal, indexes) for ordinal, event in selected)
    output = {
        'purpose': 'Post-annotation mechanical corroboration of a narrow statement-alignment discrepancy rule; frozen annotations are neither read nor modified.',
        'reference_rule': 'Use the smallest complete AST statement containing each prediction span. Require distinct before/after statement ASTs, the same lexical function/module scope, and exactly one occurrence of each AST in each endpoint in that scope. Each predicted statement must have an exact unchanged independent counterpart elsewhere in the opposite endpoint. AST equality uses ast.dump(include_attributes=False).',
        'scope_policy': 'Lexical function/class name paths, including nested scopes. Missing or duplicate named scopes are excluded. Module scope is the empty path. No renaming or cross-function matching.',
        'hashes': {'source_packet_sha256': sha(args.packet.read_bytes()),
                   'prediction_file_sha256': sha(args.predictions.read_bytes()),
                   'script_sha256': sha(Path(__file__).read_bytes())},
        'python_version': sys.version,
        'summary': {'selected_python_cases': len(cases),
                    'operator_substitution_predictions': len(results),
                    'parseable_python_pairs': sum(not r['parse_errors'] for r in coverage),
                    'predictions_with_parseable_endpoints': sum('before_containing_statement' in r and 'after_containing_statement' in r for r in results),
                    'corroborated_alignment_discrepancies': sum(r['corroborated_alignment_discrepancy'] for r in results),
                    'excluded_or_not_corroborated_predictions': sum(not r['corroborated_alignment_discrepancy'] for r in results)},
        'limitations': [
            'All operator_substitution predictions in the selected Python cases are included, including exclusions; other predictions and unselected cases are outside this check.',
            'Python standard AST parsing does not execute submitted programs. Python 2-only or invalid syntax is excluded without rewriting.',
            'AST equality proves syntactic statement identity under this explicit rule, not semantic equivalence or universal alignment truth.',
            'Compound statement fingerprints include their bodies. Repeated identical statements and ambiguous scopes cannot provide evidence under the uniqueness rule.',
            'A changed smallest containing statement is not escalated to a larger ancestor to obtain a favorable match.',
            'This check is independent of the tested extractor implementation but uses its predictions after the initial annotation pass was frozen; it is not another blinded annotation pass.',
        ],
        'case_coverage': coverage, 'predictions': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(output['summary'], sort_keys=True))


if __name__ == '__main__':
    main()
