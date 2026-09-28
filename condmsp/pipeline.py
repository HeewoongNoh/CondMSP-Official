"""Connect predicted precursor branches to operation fusion and route planning."""
from math import exp, isfinite, log

from .conditions import Conditions
from .parsing import THERMAL_OPERATIONS, operation_sequence, precursor_key


def aggregate_precursors(predictions, logprobs):
    """Aggregate distinct serialized top-10 PP outputs by unordered set (Eq. 5)."""
    if len(predictions) != len(logprobs) or len(predictions) > 10:
        raise ValueError("Expected matching PP outputs and scores, at most ten")
    groups = {}
    for precursors, logprob in zip(predictions, logprobs):
        if precursors is None or precursors == []:
            continue
        key = precursor_key(precursors)
        if not isfinite(logprob):
            raise ValueError("PP sequence log probabilities must be finite")
        group = groups.setdefault(key, {"precursors": sorted(set(precursors)), "scores": {}})
        serialized = repr(list(precursors))
        group["scores"].setdefault(serialized, logprob)
    result = []
    for rank, (key, group) in enumerate(groups.items(), 1):
        values = list(group["scores"].values())
        maximum = max(values)
        result.append({"k": rank, "precursors": group["precursors"], "key": key,
                       "log_pp_mass": maximum + log(sum(exp(v - maximum) for v in values))})
    return result


def build_routes(target, pp_predictions, pp_logprobs, branch_predictions, index, fusion):
    """Construct all branches using predictions for that exact (target,p) pair.

    branch_predictions contains target, precursors, predicted_conditions, and
    sop_predictions (raw ordered SOP beams). No reference fields are read.
    """
    branches = {}
    for prediction in branch_predictions:
        if prediction["target"] != target:
            raise ValueError("A branch belongs to another target")
        key = precursor_key(prediction["precursors"])
        if key in branches:
            raise ValueError("Duplicate precursor branch")
        branches[key] = prediction
    groups = aggregate_precursors(pp_predictions, pp_logprobs)
    if set(branches) != {group["key"] for group in groups}:
        raise ValueError("Every predicted precursor set needs its own condition and SOP predictions")
    routes = []
    for group in groups:
        branch = branches[group["key"]]
        condition = Conditions(**branch["predicted_conditions"])
        generated = []
        for response in branch["sop_predictions"]:
            try:
                generated.append(operation_sequence(response))
            except (ValueError, SyntaxError, AttributeError, TypeError):
                continue
        retrieved = index.retrieve(group["precursors"], condition)
        for rank, operations in enumerate(fusion.fuse(generated, retrieved), 1):
            routes.append({"id": f"{group['k']}:{rank}", "k": group["k"], "j": rank,
                           "precursors": group["precursors"], "operations": list(operations),
                           "log_pp_mass": group["log_pp_mass"], "program": condition.program(),
                           "H": sum(op in THERMAL_OPERATIONS for op in operations)})
    return routes
