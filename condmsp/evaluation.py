"""Operation exact match and paired-reference recipe recovery (Appendix B.5)."""
from .parsing import operation_sequence, precursor_key


def operation_exact_at_k(candidates, reference, k):
    if k < 1:
        raise ValueError("k must be positive")
    reference = operation_sequence(reference)
    # Slice raw beams before testing: standalone evaluation does not deduplicate.
    for candidate in candidates[:k]:
        try:
            if operation_sequence(candidate) == reference:
                return True
        except (ValueError, SyntaxError, AttributeError, TypeError):
            continue
    return False


def recipe_recovery(selected_routes, references):
    """Precursor set and operations must match the same reference recipe."""
    truth = {(precursor_key(r["precursors"]), operation_sequence(r["operations"])) for r in references}
    return any((precursor_key(r["precursors"]), operation_sequence(r["operations"])) in truth
               for r in selected_routes)
