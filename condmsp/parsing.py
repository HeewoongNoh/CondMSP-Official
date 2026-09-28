"""Parse list-valued model responses without using reference answers."""
import ast

OPERATIONS = ("heating", "sintering", "annealing", "mixing", "shaping", "quenching", "drying")
THERMAL_OPERATIONS = frozenset(("heating", "sintering", "annealing"))


def parse_list(value):
    if isinstance(value, list):
        return value
    start = value.find("[")
    if start < 0:
        raise ValueError("No output list")
    depth, quote, escaped = 0, None, False
    for end in range(start, len(value)):
        char = value[end]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                result = ast.literal_eval(value[start:end + 1])
                if isinstance(result, list):
                    return result
                break
    raise ValueError("Incomplete output list")


def operation_sequence(response):
    """Accept an operation list or the four-slot SOP response in Appendix G."""
    value = parse_list(response)
    if len(value) == 4 and (isinstance(value[-1], list) or str(value[-1]).startswith("[")):
        value = parse_list(value[-1])
    if not all(isinstance(op, str) and op in OPERATIONS for op in value):
        raise ValueError("SOP output must use the seven operation labels")
    return tuple(value)


def precursor_key(precursors):
    """Unordered set key from Appendix B.6; formula case is otherwise retained."""
    if not isinstance(precursors, (list, tuple)) or not precursors:
        raise ValueError("A precursor set must be a nonempty list")
    if not all(isinstance(p, str) and p.strip() for p in precursors):
        raise ValueError("Precursor formulas must be nonempty strings")
    return tuple(sorted({p.lower().replace(" ", "").strip() for p in precursors}))
