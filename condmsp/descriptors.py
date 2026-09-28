"""Magpie-based target/precursor composition features (Appendix B.3)."""
from functools import lru_cache
import warnings

import numpy as np
from pymatgen.core import Composition, Element

PROPERTIES = ("Z", "atomic_mass", "atomic_radius", "X", "row", "group",
              "melting_point", "boiling_point", "thermal_conductivity", "molar_volume")


@lru_cache(maxsize=None)
def element_properties(symbol):
    element = Element(symbol)
    values = []
    for name in PROPERTIES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            try:
                values.append(float(getattr(element, name)))
            except (TypeError, ValueError, AttributeError):
                values.append(np.nan)
    return np.asarray(values)


@lru_cache(maxsize=65536)
def composition_features(formula):
    amounts = Composition(formula).get_el_amt_dict()
    if not amounts:
        raise ValueError(f"Empty composition: {formula!r}")
    properties = np.asarray([element_properties(e) for e in amounts])
    weights = np.asarray(list(amounts.values()), dtype=float)
    weights /= weights.sum()
    features = []
    for column in properties.T:
        available = ~np.isnan(column)
        if not available.any():
            features.extend([np.nan] * 5)
            continue
        values, fractions = column[available], weights[available]
        fractions = fractions / fractions.sum()
        mean = (values * fractions).sum()
        features.extend((mean, values.min(), values.max(), values.max() - values.min(),
                         np.sqrt(((values - mean) ** 2 * fractions).sum())))
    features.extend((len(amounts), (weights ** 2).sum()))
    return np.asarray(features)


def features(target, precursors):
    """h(m,p) = [phi(m), mean(phi(p)), mean(phi(p))-phi(m)]."""
    if not precursors:
        raise ValueError("At least one precursor is required")
    target_features = composition_features(target)
    precursor_features = []
    for precursor in precursors:
        try:
            precursor_features.append(composition_features(precursor))
        except (ValueError, TypeError, KeyError):
            continue
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = (np.nanmean(precursor_features, axis=0) if precursor_features
                else np.full_like(target_features, np.nan))
    return np.concatenate((target_features, mean, mean - target_features))
