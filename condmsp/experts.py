"""Variable-specific gradient boosting experts from Appendix B.3."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .conditions import ATMOSPHERES
from .descriptors import features


class ConditionExperts:
    def __init__(self):
        self.models = {}

    def fit(self, records):
        """Fit only supplied training records carrying the relevant annotation."""
        feature_rows = [features(r["target"], r["precursors"]) for r in records]
        for variable in ("temp", "time", "atmos"):
            indices, labels = [], []
            for index, record in enumerate(records):
                label = record.get("conditions", {}).get(variable)
                if isinstance(label, list):
                    label = max(label) if label else None
                if label is None:
                    continue
                if variable == "atmos":
                    if label not in (*ATMOSPHERES, "nonair"):
                        raise ValueError("Unknown atmosphere annotation")
                    label = int(label != "air")
                else:
                    label = float(label)
                    if not np.isfinite(label) or (variable == "time" and label < 0):
                        raise ValueError("Invalid numeric condition annotation")
                indices.append(index)
                labels.append(label)
            if not indices:
                raise ValueError(f"No training annotations for {variable}")
            x = np.asarray([feature_rows[i] for i in indices])
            y = np.asarray(labels)
            if variable == "atmos":
                if len(set(labels)) != 2:
                    raise ValueError("Atmosphere training needs both air and nonair labels")
                model = HistGradientBoostingClassifier(
                    max_iter=400, learning_rate=0.06, class_weight="balanced", random_state=0)
            else:
                model = HistGradientBoostingRegressor(
                    max_iter=300, learning_rate=0.06, loss="absolute_error", random_state=0)
                if variable == "time":
                    y = np.log1p(np.maximum(y, 0))
            self.models[variable] = model.fit(x, y)
        return self

    def predict(self, records):
        x = np.asarray([features(r["target"], r["precursors"]) for r in records])
        if not len(x):
            return []
        temp = self.models["temp"].predict(x)
        time = np.expm1(self.models["time"].predict(x))
        atmos = self.models["atmos"]
        column = list(atmos.classes_).index(1)
        probabilities = atmos.predict_proba(x)[:, column]
        return [{"temp": float(t), "time": float(h), "nonair_probability": float(p)}
                for t, h, p in zip(temp, time, probabilities)]
