"""PP prompts and the joint-condition/SOP templates in Appendix G."""
from .conditions import ATMOSPHERES, Conditions
from .parsing import OPERATIONS

SYSTEM = "You are an expert solid-state chemist planning a material synthesis."
TYPE_ORDER = ("carbonate", "nitrate", "ammonium", "phosphate", "oxide", "other")
GROUPS = ["oxide", "alloy", "phosphate", "pyrophosphate", "halide", "oxyhalide",
          "carbide", "nitride", "selenide", "sulfide", "other"]
TIME_BINS = (0, 0.5, 1, 2, 4, 8, 16, 32, 64, 128)


def precursor_types(precursors):
    def classify(formula):
        formula = formula.replace(" ", "")
        lower = formula.lower()
        for marker, label in (("no3", "nitrate"), ("nh4", "ammonium"), ("po4", "phosphate")):
            if marker in lower:
                return label
        if "co3" in lower and ("CO3" in formula or "Co" not in formula):
            return "carbonate"
        return "oxide" if "O" in formula else "other"
    present = {classify(p) for p in precursors}
    return [kind for kind in TYPE_ORDER if kind in present]


def pp_prompt(target):
    return (f"Task:\nGiven the target compound {[target]!r}, propose the set of precursor compounds "
            "for its solid-state synthesis.\nAnswer with a Python list of precursor formula strings, "
            "e.g. ['CaCO3', 'TiO2'].")


def joint_prompt(target, precursors):
    return (f"[TASK: conditions] Given the target compound {[target]!r} and the selected precursors "
            f"{list(precursors)!r}, predict the solid-state synthesis conditions: the maximum heating "
            "temperature (degrees Celsius), the maximum heating time (hours), and the heating "
            f"atmosphere (one of {list(ATMOSPHERES)!r}).\n"
            "Answer ONLY with a Python list of 'key=value' items in this order "
            "(include only the conditions you can predict): "
            "['temp=<int>', 'time=<number>', 'atmos=<class>']. "
            "Example: ['temp=1200', 'time=12', 'atmos=air'].")


def condition_block(conditions: Conditions):
    parts = []
    if conditions.temp is not None:
        center = int(round(conditions.temp))
        parts.append(f"temp in {center - 100}-{center + 100} C")
    if conditions.time is not None:
        time = conditions.time
        description = "time over 128 h"
        for low, high in zip(TIME_BINS, TIME_BINS[1:]):
            if low <= time < high:
                description = f"time in {low:g}-{high:g} h"
                break
        parts.append(description)
    if conditions.atmos is not None:
        parts.append(f"atmos={conditions.atmos}")
    return "[CONDITIONS] " + ", ".join(parts) + " [/CONDITIONS]\n" if parts else ""


def sop_prompt(target, precursors, conditions=None):
    block = condition_block(conditions) if conditions is not None else ""
    return (block + "[PRECURSOR_TYPES]\n"
            f"types_present: {', '.join(precursor_types(precursors))}\n[/PRECURSOR_TYPES]\n\n\n"
            f"Task:\nGiven the target compound {[target]!r}, first classify its material group,\n"
            f"then based on the selected precursors {list(precursors)!r},\n"
            "propose one plausible synthesis operation sequence using only the following operations:\n"
            f"{list(OPERATIONS)!r}.\n\nTypically, two or more precursors are required.\n\n"
            "The possible material groups are:\n"
            "['oxide', 'alloy', 'phosphate', 'pyrophosphate', 'halide', 'oxyhalide',\n"
            " 'carbide', 'nitride', 'selenide', 'sulfide', 'other'].\n\nOutput format:\n"
            "[['material group'], ['precursor_type1', 'precursor_type2', ..., 'precursor_typeK'], "
            "['precursor1', 'precursor2', ..., 'precursorN'], ['op1', 'op2', ..., 'opM']]\n\n"
            "Return only the Python list of single-quoted strings with no extra text or explanation.\n")


def messages(prompt, response=None):
    result = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    if response is not None:
        result.append({"role": "assistant", "content": repr(response)})
    return result


def condition_response(record):
    """Omit missing labels; summarize temperature/time with their maxima."""
    fields = []
    for key in ("temp", "time"):
        value = record.get(key)
        if isinstance(value, list):
            value = max(value) if value else None
        if value is not None:
            fields.append(f"{key}={int(round(value)) if key == 'temp' else format(value, 'g')}")
    atmosphere = record.get("atmos")
    if atmosphere is not None:
        if atmosphere not in ATMOSPHERES:
            raise ValueError("Condition supervision uses the six atmosphere labels")
        fields.append("atmos=" + atmosphere)
    if not fields:
        raise ValueError("Joint-condition training requires at least one observed condition")
    return fields
