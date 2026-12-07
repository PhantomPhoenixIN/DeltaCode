"""Versioned static evidence. Counts encode observations, not behavioral claims."""
import ast
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
import hashlib
from importlib import import_module
import re

import numpy as np
from tree_sitter import Language, Parser

from deltacode.representation import COMMENTS, FEATURES, LANGUAGES, NODE_KIND

LEXICAL = ("insertions", "deletions", "replaced_tokens", "token_edit_cost",
           "lines_added", "lines_removed", "relative_token_cost", "first_edit_position",
           "masked_added", "masked_removed", "changed_bigrams", "comments_added",
           "comments_removed", "layout_only")
STRUCTURAL = ("max_depth_delta", "declaration_delta", "expression_delta", "control_delta")
CONTEXT = ("context_histogram_delta", "function_changed", "branch_changed", "loop_changed",
           "return_changed", "path_changed", "depth_delta", "unmatched_old", "unmatched_new")
ROLE_TYPES = {
    "binary_operator": "binary", "binary_expression": "binary",
    "comparison_operator": "comparison", "boolean_operator": "logical",
    "unary_operator": "unary", "unary_expression": "unary", "not_operator": "unary",
    "call": "call", "call_expression": "call", "method_invocation": "call",
    "subscript": "index", "subscript_expression": "index", "array_access": "index",
    "assignment": "assignment", "assignment_expression": "assignment",
    "augmented_assignment": "assignment", "return_statement": "return",
    "cast_expression": "cast", "conditional_expression": "conditional",
    "ternary_expression": "conditional", "if_statement": "conditional",
    "while_statement": "loop", "for_statement": "loop",
}
RELATIONAL = ("operand_swap", "ordered_subtraction_or_comparison_swap", "operator_substitution",
              "literal_substitution", "numeric_threshold_change", "call_target_change",
              "argument_swap", "argument_change", "index_change", "assignment_target_change",
              "assignment_source_change", "return_substitution", "polarity_change",
              "cast_change", "conditional_change", "loop_condition_change",
              "short_circuit_change", "identifier_role_change", "structural_role_added",
              "structural_role_removed")
DEPENDENCY = ("python_proxy_available", "return_argument_set_change", "return_argument_count_delta",
              "control_node_delta", "max_control_depth_delta")
RAW_NAMES = tuple(f"node_bucket_{i}" for i in range(64))
CHANNELS = {"l0": LEXICAL, "structure": STRUCTURAL, "context": CONTEXT,
            "relational": RELATIONAL, "dependency": DEPENDENCY, "raw_ast": RAW_NAMES}
PARENS = {"parenthesized_expression", "parenthesized_list_splat"}
IDENTIFIERS = {"identifier", "field_identifier", "type_identifier"}
OPERATORS = set("+-*/%<>=!&|^~") | {"and", "or", "not", "is", "in"}
NUMERIC = re.compile(r"^[0-9]")


@lru_cache(maxsize=len(LANGUAGES))
def parser_for(language):
    return Parser(Language(import_module(f"tree_sitter_{language}").language()))


@lru_cache(maxsize=2048)
def node_bucket(kind):
    return int.from_bytes(hashlib.blake2b(kind.encode(), digest_size=2).digest(), "little") % len(RAW_NAMES)


def payload(node):
    while node.type in PARENS and len(node.named_children) == 1:
        node = node.named_children[0]
    return node


def spelling(node, source):
    return source[node.start_byte:node.end_byte].decode()


def tokens_for(node, source, roles=None):
    stack = [node]
    result = []
    while stack:
        child = payload(stack.pop())
        if child.type in COMMENTS:
            continue
        if child.children:
            stack.extend(reversed(child.children))
        else:
            word = spelling(child, source)
            if roles is not None and child.type in IDENTIFIERS:
                word = roles.setdefault(word, f"identifier:{len(roles)}")
            result.append(word)
    return tuple(result)


def inspect_endpoint(code, language, roles):
    source = code.encode()
    root = parser_for(language).parse(source).root_node
    if root.has_error:
        return None
    result = {"tokens": [], "masked": [], "comments": [], "roles": {}, "contexts": Counter(),
              "raw": Counter(), "depth": 0, "control_depth": 0, "control_nodes": 0}
    leaves = [root]
    while leaves:
        node = leaves.pop()
        if node.type in COMMENTS:
            result["comments"].append(spelling(node, source))
            continue
        if node.is_named:
            result["raw"][node.type] += 1
        if node.children:
            leaves.extend(reversed(node.children))
        else:
            word = spelling(node, source)
            result["tokens"].append(word)
            result["masked"].append("<identifier>" if node.type in IDENTIFIERS else word)

    stack = [(root, (), ())]
    while stack:
        node, path, parents = stack.pop()
        node = payload(node)
        if node.type in COMMENTS:
            continue
        kind = NODE_KIND.get(node.type, node.type)
        result["depth"] = max(result["depth"], len(path))
        if kind in {"branch", "loop"}:
            result["control_nodes"] += 1
        control = sum(value in {"branch", "loop"} for value in parents)
        result["control_depth"] = max(result["control_depth"], control)
        role = ROLE_TYPES.get(node.type)
        if role:
            operands = [child for child in node.named_children if child.type not in COMMENTS]
            if role == "call":
                arguments = node.child_by_field_name("arguments")
                if arguments is not None:
                    operands = [child for child in operands if child != arguments]
                    operands.extend(child for child in arguments.named_children if child.type not in COMMENTS)
            fields = tuple(tokens_for(child, source, roles) for child in operands)
            signs = tuple(child.type for child in node.children if not child.is_named
                          and (child.type in OPERATORS or child.type[0] in OPERATORS))
            result["roles"][path] = (role, fields, signs, node.start_byte, node.end_byte)
            result["contexts"][kind, parents[-3:]] += 1
        children = [child for child in node.children if child.type not in COMMENTS]
        stack.extend((child, path + (index,), parents + (kind,))
                     for index, child in reversed(list(enumerate(children))))
    return result


def edit_counts(old, new):
    # Sequence alignment is deterministic. The cost is this edit script's
    # insertion/deletion cost, not an optimal Levenshtein distance.
    added = removed = replaced = 0
    first = 1.0
    for op, a, b, c, d in SequenceMatcher(None, old, new, autojunk=True).get_opcodes():
        if op == "equal":
            continue
        added += d - c
        removed += b - a
        replaced += min(b - a, d - c)
        first = min(first, a / max(len(old), 1))
    return added, removed, replaced, first


def lexical(before, after, old, new):
    a, d, r, first = edit_counts(old["tokens"], new["tokens"])
    la, ld, _, _ = edit_counts(before.splitlines(), after.splitlines())
    ma, md, _, _ = edit_counts(old["masked"], new["masked"])
    ca, cd, _, _ = edit_counts(old["comments"], new["comments"])
    diff = Counter(zip(new["masked"], new["masked"][1:]))
    diff.subtract(zip(old["masked"], old["masked"][1:]))
    return dict(zip(LEXICAL, (a, d, r, a + d, la, ld, (a+d)/max(len(old["tokens"]), len(new["tokens"]), 1),
                              first, ma, md, sum(map(abs, diff.values())), ca, cd,
                              int(before != after and a + d + ca + cd == 0))))


def relational(old, new):
    left, right = old["roles"], new["roles"]
    changes = Counter()
    events = []
    for path in left.keys() - right.keys():
        changes["structural_role_removed"] += 1
    for path in right.keys() - left.keys():
        changes["structural_role_added"] += 1
    for path in sorted(left.keys() & right.keys()):
        kind, a, op, start, end = left[path]
        new_kind, b, new_op, new_start, new_end = right[path]
        if kind != new_kind:
            changes.update(("structural_role_removed", "structural_role_added"))
            continue
        if (a, op) == (b, new_op):
            continue
        flags = []
        if op != new_op:
            flags.append("operator_substitution")
        if len(a) == len(b) == 2 and a == b[::-1] and kind in {"binary", "comparison", "logical"}:
            flags.append("operand_swap")
            if op == new_op and op and op[0] in {"-", "/", "//", "%", "<", "<=", ">", ">="}:
                flags.append("ordered_subtraction_or_comparison_swap")
        if tuple(t for seq in a for t in seq if NUMERIC.match(t)) != tuple(t for seq in b for t in seq if NUMERIC.match(t)):
            flags.append("literal_substitution")
            if kind in {"comparison", "conditional", "loop"}:
                flags.append("numeric_threshold_change")
        if kind == "call" and a and b:
            if a[0] != b[0]:
                flags.append("call_target_change")
            if a[1:] != b[1:]:
                flags.append("argument_change")
                if len(a) == len(b) and Counter(a[1:]) == Counter(b[1:]):
                    flags.append("argument_swap")
        if kind == "assignment" and a and b:
            if a[0] != b[0]:
                flags.append("assignment_target_change")
            if a[1:] != b[1:]:
                flags.append("assignment_source_change")
        by_kind = {"index": "index_change", "return": "return_substitution", "unary": "polarity_change",
                   "cast": "cast_change", "conditional": "conditional_change", "loop": "loop_condition_change",
                   "logical": "short_circuit_change"}
        if kind in by_kind:
            flags.append(by_kind[kind])
        if tuple(t for seq in a for t in seq if t.startswith("identifier:")) != tuple(
                t for seq in b for t in seq if t.startswith("identifier:")):
            flags.append("identifier_role_change")
        changes.update(flags)
        if flags:
            events.append({"path": path, "old_span": (start, end), "new_span": (new_start, new_end),
                           "evidence": flags, "alignment": "same_ast_path_heuristic"})
    return changes, events


def argument_dependencies(code):
    """Transitive argument references for a deliberately restricted Python subset."""
    try:
        module = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return None
    if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
        return None
    function = module.body[0]
    args = function.args
    if function.decorator_list or args.vararg or args.kwarg or args.kwonlyargs:
        return None
    definitions = {arg.arg: {index} for index, arg in enumerate(args.posonlyargs + args.args)}
    permitted = (ast.Name, ast.Load, ast.Constant, ast.BinOp, ast.UnaryOp, ast.BoolOp,
                 ast.Compare, ast.operator, ast.unaryop, ast.boolop, ast.cmpop)
    for index, statement in enumerate(function.body):
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
            target = statement.targets[0].id
        elif isinstance(statement, ast.Return) and index == len(function.body) - 1:
            target = None
        else:
            return None
        nodes = list(ast.walk(statement.value)) if statement.value is not None else []
        names = {node.id for node in nodes if isinstance(node, ast.Name)}
        if any(not isinstance(node, permitted) for node in nodes) or not names <= definitions.keys():
            return None
        dependencies = set().union(*(definitions[name] for name in names))
        if target is None:
            return dependencies
        definitions[target] = dependencies
    return None


def extract(before, after, language, include_events=False):
    if language not in LANGUAGES:
        return {"available": False, "reason": "unsupported_language"}
    identifiers = {}
    old = inspect_endpoint(before, language, identifiers)
    new = inspect_endpoint(after, language, identifiers)
    if old is None or new is None:
        return {"available": False, "reason": "parse_error"}
    raw = np.zeros(len(RAW_NAMES), dtype=np.float32)
    for kind in old["raw"].keys() | new["raw"].keys():
        raw[node_bucket(kind)] += new["raw"][kind] - old["raw"][kind]
    structure = [new["depth"] - old["depth"], sum(new["raw"][k] - old["raw"][k] for k in new["raw"].keys() | old["raw"].keys() if "declaration" in k),
                 sum(new["raw"][k] - old["raw"][k] for k in new["raw"].keys() | old["raw"].keys() if "expression" in k),
                 new["control_nodes"] - old["control_nodes"]]
    removed = old["contexts"] - new["contexts"]
    added = new["contexts"] - old["contexts"]
    changed = added + removed
    context = [sum(changed.values())]
    context.extend(sum(count for (_, ancestors), count in changed.items() if kind in ancestors)
                   for kind in ("function", "branch", "loop", "return"))
    context.extend((len(old["roles"].keys() ^ new["roles"].keys()), new["depth"] - old["depth"],
                    sum(removed.values()), sum(added.values())))
    relation, events = relational(old, new)
    prev, curr = (argument_dependencies(before), argument_dependencies(after)) if language == "python" else (None, None)
    available = prev is not None and curr is not None
    result = {"available": True, "dependency_status": "approximate" if available else "unavailable",
              "l0": list(lexical(before, after, old, new).values()), "raw_ast": raw.tolist(),
              "structure": structure, "context": context,
              "relational": [relation[name] for name in RELATIONAL],
              "dependency": [int(available), len(prev ^ curr) if available else 0,
                             len(curr)-len(prev) if available else 0, new["control_nodes"]-old["control_nodes"],
                             new["control_depth"]-old["control_depth"]]}
    if include_events:
        result["events"] = events
    return result
