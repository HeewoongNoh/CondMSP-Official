"""Precursor-overlap votes with a temperature/log-time kernel (Eqs. 1-2)."""
from collections import Counter, defaultdict
from math import exp, log1p

from .conditions import Conditions
from .parsing import operation_sequence, precursor_key


class ProcedureIndex:
    def __init__(self, training_procedures):
        """Each record has precursors, operations and predicted_conditions.

        Database predictions must come from the frozen query condition model.
        Recorded condition labels are not consumed by this index.
        """
        self.procedures = []
        self.inverted = defaultdict(list)
        for record in training_procedures:
            condition = Conditions(**record["predicted_conditions"])
            if condition.temp is None or condition.time is None:
                raise ValueError("Retrieval requires predicted temperature and time on every record")
            index = len(self.procedures)
            self.procedures.append((operation_sequence(record["operations"]), condition))
            for precursor in precursor_key(record["precursors"]):
                self.inverted[precursor].append(index)

    def retrieve(self, precursors, conditions, limit=30):
        if conditions.temp is None or conditions.time is None:
            raise ValueError("Query temperature and time are required")
        log_time = log1p(conditions.time)
        votes = Counter()
        for precursor in precursor_key(precursors):
            for index in self.inverted.get(precursor, ()):
                operations, other = self.procedures[index]
                if operations:
                    weight = exp(-abs(conditions.temp - other.temp) / 200.0
                                 - abs(log_time - log1p(other.time)))
                    votes[operations] += weight
        return [operations for operations, _ in votes.most_common(limit)]
