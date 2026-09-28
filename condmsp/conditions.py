"""Hybrid joint/expert condition predictions (Section 3.1, Appendix B.3)."""
from dataclasses import asdict, dataclass
from math import expm1, isfinite, log1p

from .parsing import parse_list

ATMOSPHERES = ("air", "nitrogen", "oxygen", "hydrogen", "argon", "other")


def numeric(value):
    if value is None:
        return None
    value = float(value)
    return value if isfinite(value) else None


@dataclass(frozen=True)
class Conditions:
    temp: float | None = None
    time: float | None = None
    atmos: str | None = None

    def __post_init__(self):
        for name in ("temp", "time"):
            value = getattr(self, name)
            if value is not None and not isfinite(value):
                raise ValueError(f"Non-finite {name}")
        if self.time is not None and self.time < 0:
            raise ValueError("Time must be nonnegative hours")
        if self.atmos not in (None, "air", "nonair"):
            raise ValueError("Downstream atmosphere must be air/nonair or absent")

    def to_dict(self):
        return asdict(self)

    def program(self):
        if self.temp is None or self.time is None:
            raise ValueError("Planning requires predicted temperature and time")
        return [self.temp, self.time, self.atmos or "air"]


def parse_joint(response):
    """Read fields from the top-ranked joint-condition beam only."""
    result = {}
    for item in parse_list(response):
        if not isinstance(item, str) or "=" not in item:
            continue
        key, value = (part.strip() for part in item.split("=", 1))
        if key in ("temp", "time"):
            try:
                number = numeric(value)
                if number is not None and (key != "time" or number >= 0):
                    result[key] = number
            except ValueError:
                pass
        elif key == "atmos" and value.lower() in ATMOSPHERES:
            result[key] = value.lower()
    return result


def gate(joint, expert, threshold, logarithmic=False):
    joint, expert = numeric(joint), numeric(expert)
    if joint is None:
        return expert
    if expert is None:
        return joint
    x, y = joint, expert
    if logarithmic:
        x, y = log1p(max(x, 0.05)), log1p(max(y, 0.05))
    combined = x if abs(x - y) <= threshold else (x + y) / 2
    return expm1(combined) if logarithmic else combined


def combine(joint, expert):
    """Use the validation-selected thresholds reported in Appendix B.3.

    Experts provide temp, time and nonair_probability. An omitted joint
    atmosphere stays absent in prompts; Conditions.program defaults it to air.
    """
    atmosphere = None
    if joint.get("atmos") is not None:
        label = joint["atmos"]
        if label not in ATMOSPHERES:
            raise ValueError("Unknown joint atmosphere label")
        probability = numeric(expert.get("nonair_probability"))
        if probability is not None and not 0 <= probability <= 1:
            raise ValueError("Atmosphere probability must lie in [0, 1]")
        score = gate(float(label != "air"), probability, 0.3)
        atmosphere = "nonair" if score >= 0.4 else "air"
    return Conditions(
        temp=gate(joint.get("temp"), expert.get("temp"), 20.0),
        time=gate(joint.get("time"), expert.get("time"), 0.4, logarithmic=True),
        atmos=atmosphere,
    )
