"""Parser observations and direction-preserving localized edit evidence."""
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from importlib import import_module

from tree_sitter import Language, Parser

LANGUAGES = ("python", "java", "c", "cpp")
KINDS = {
    "function": {"function_definition", "method_declaration", "constructor_declaration"},
    "branch": {"if_statement", "conditional_expression", "ternary_expression"},
    "loop": {"for_statement", "enhanced_for_statement", "while_statement", "do_statement"},
    "return": {"return_statement"},
    "break": {"break_statement"},
    "continue": {"continue_statement"},
    "throw": {"raise_statement", "throw_statement"},
    "handler": {"except_clause", "catch_clause"},
    "finally": {"finally_clause"},
    "call": {"call", "method_invocation", "call_expression"},
    "index": {"subscript", "subscript_expression", "array_access"},
    "attribute": {"attribute", "field_expression", "field_access"},
    "assignment": {"assignment", "assignment_expression"},
    "augmented": {"augmented_assignment", "update_expression"},
    "number": {"integer", "float", "number_literal", "decimal_integer_literal",
               "hex_integer_literal", "octal_integer_literal", "binary_integer_literal",
               "decimal_floating_point_literal", "hex_floating_point_literal"},
    "string": {"string", "string_literal", "concatenated_string"},
    "boolean": {"true", "false"},
    "null": {"none", "null_literal", "nullptr"},
}
OPERATORS = {
    "+": "add", "-": "subtract", "*": "multiply", "%": "remainder",
    "<": "less", "<=": "less_equal", ">": "greater", ">=": "greater_equal",
    "==": "equal", "!=": "not_equal", "and": "short_and", "&&": "short_and",
    "or": "short_or", "||": "short_or", "&": "ampersand", "|": "pipe",
    "^": "caret", "<<": "left_shift", ">>": "right_shift", "=": "store",
    "+=": "add_store", "-=": "subtract_store", "*=": "multiply_store",
}
EXPRESSION = {"binary_expression", "binary_operator", "boolean_operator", "comparison_operator",
              "assignment", "assignment_expression", "augmented_assignment"}
NODE_KIND = {node: kind for kind, nodes in KINDS.items() for node in nodes}
FEATURES = tuple(KINDS) + tuple(sorted(set(OPERATORS.values()))) + (
    "python_true_division", "python_floor_division", "typed_division",
    "condition_operator", "loop_condition_operator", "return_operator",
)
COMMENTS = {"comment", "line_comment", "block_comment"}


@dataclass(frozen=True)
class Observation:
    kind: str
    value: str
    region: tuple[int, int]
    context: str

    @property
    def signature(self):
        return self.kind, self.value, self.context


def observe(source, language):
    if language not in LANGUAGES:
        return None
    parser = Parser(Language(import_module(f"tree_sitter_{language}").language()))
    raw = source.encode("utf-8")
    tree = parser.parse(raw)
    if tree.root_node.has_error:
        return None
    observations = []
    tokens = []

    def add(kind, node, context, value=""):
        observations.append(Observation(kind, value, (node.start_byte, node.end_byte), context))

    stack = [(tree.root_node, "")]
    while stack:
        node, context = stack.pop()
        if node.type in COMMENTS:
            continue
        kind = NODE_KIND.get(node.type)
        spelling = raw[node.start_byte:node.end_byte].decode("utf-8")
        if kind:
            add(kind, node, context, spelling if kind in {"number", "boolean", "null", "string"} else "")
        if not node.children:
            tokens.append(spelling)
        children = []
        for index, child in enumerate(node.children):
            role = node.field_name_for_child(index)
            child_context = context
            if role in {"condition", "right"} and kind == "loop":
                child_context = "loop_condition_operator"
            elif role == "condition":
                child_context = "condition_operator"
            elif kind == "return":
                child_context = "return_operator"
            if node.type in EXPRESSION and not child.is_named:
                operator = OPERATORS.get(child.type)
                if child.type == "/":
                    operator = "python_true_division" if language == "python" else "typed_division"
                elif child.type == "//" and language == "python":
                    operator = "python_floor_division"
                if operator:
                    add(operator, child, child_context)
                    if child_context:
                        add(child_context, child, child_context, operator)
            children.append((child, child_context))
        stack.extend(reversed(children))
    observations.sort(key=lambda item: item.region)
    return observations, tokens


def represent(before, after, language):
    old = observe(before, language)
    new = observe(after, language)
    if old is None or new is None:
        return {"available": False, "signed": None, "relative": None, "events": None}
    old_obs, old_tokens = old
    new_obs, new_tokens = new
    counts_old = Counter(item.kind for item in old_obs)
    counts_new = Counter(item.kind for item in new_obs)
    signed = {k: counts_new[k] - counts_old[k] for k in FEATURES}
    relative = {k: signed[k] / max(counts_old[k], counts_new[k], 1) for k in FEATURES}
    old_keys = [item.signature for item in old_obs]
    new_keys = [item.signature for item in new_obs]
    swap = old_keys > new_keys
    left, right = (new_keys, old_keys) if swap else (old_keys, new_keys)
    matcher = SequenceMatcher(None, left, right, autojunk=False)
    events = []
    for operation, l1, l2, r1, r2 in matcher.get_opcodes():
        if operation == "equal":
            continue
        old_range, new_range = ((r1, r2), (l1, l2)) if swap else ((l1, l2), (r1, r2))
        removed = old_obs[slice(*old_range)]
        added = new_obs[slice(*new_range)]
        change = "replacement" if removed and added else "deletion" if removed else "addition"
        events.append({"change_type": change, "old": removed, "new": added,
                       "mapping_confidence": "sequence_heuristic",
                       "observation_availability": True})
    return {"available": True, "signed": signed, "relative": relative, "events": events,
            "before_tokens": old_tokens, "after_tokens": new_tokens}


def local_vector(events):
    counts = Counter()
    for event in events:
        for side in ("old", "new"):
            counts.update((side, item.kind) for item in event[side])
    return {f"{side}_{kind}": counts[side, kind] for side in ("old", "new") for kind in FEATURES}
