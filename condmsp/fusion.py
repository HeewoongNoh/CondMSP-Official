"""Validation rank calibration and noisy-OR fusion (Eq. 3)."""
from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression


def distinct(candidates, limit=30):
    return list(dict.fromkeys(tuple(c) for c in candidates))[:limit]


def fit_rank_scores(validation_candidates, references):
    if len(validation_candidates) != len(references):
        raise ValueError("Validation candidates and references must be aligned")
    ranks, exact = [], []
    for candidates, reference in zip(validation_candidates, references):
        for rank, candidate in enumerate(distinct(candidates)):
            ranks.append(rank)
            exact.append(candidate == tuple(reference))
    if not ranks:
        raise ValueError("Cannot calibrate an empty validation candidate pool")
    calibrator = IsotonicRegression(increasing=False, out_of_bounds="clip", y_min=1e-6, y_max=1-1e-6)
    return calibrator.fit(ranks, exact).predict(np.arange(30)).tolist()


@dataclass
class RankFusion:
    llm_scores: list[float]
    retrieval_scores: list[float]

    def __post_init__(self):
        for values in (self.llm_scores, self.retrieval_scores):
            if len(values) != 30 or not all(0 <= p <= 1 for p in values):
                raise ValueError("Each source needs 30 rank scores in [0,1]")
            if any(a < b for a, b in zip(values, values[1:])):
                raise ValueError("Rank scores must be non-increasing")

    @classmethod
    def fit(cls, llm_validation, retrieval_validation, references):
        return cls(fit_rank_scores(llm_validation, references),
                   fit_rank_scores(retrieval_validation, references))

    def fuse(self, llm_candidates, retrieval_candidates):
        llm, retrieval = distinct(llm_candidates), distinct(retrieval_candidates)
        left = {candidate: self.llm_scores[i] for i, candidate in enumerate(llm)}
        right = {candidate: self.retrieval_scores[i] for i, candidate in enumerate(retrieval)}
        union = list(dict.fromkeys(llm + retrieval))
        def score(candidate):
            return 1 - (1 - left.get(candidate, 0.0)) * (1 - right.get(candidate, 0.0))
        return sorted(union, key=lambda candidate: -score(candidate))[:30]
