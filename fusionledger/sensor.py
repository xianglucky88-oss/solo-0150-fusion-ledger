from dataclasses import dataclass
from math import isfinite
from .bias import Bias, coerce_bias

@dataclass(frozen=True)
class Sensor:
    name: str
    position_gain: float
    velocity_gain: float
    variance: float
    priority: int = 0
    bias: Bias | None = None
    # Convenience registration vocabulary: a pre-session zero-bias prior with
    # ``bias_uncertainty`` interpreted as a standard deviation (matching the
    # ``sigma`` convention used by interval bands).  Prefer ``bias=Bias(...)``
    # where the second value is a variance.
    bias_estimate: float | None = None
    bias_variance: float | None = None
    bias_uncertainty: float | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or type(self.priority) is not int:
            raise ValueError('invalid sensor identity')
        if (not all(map(isfinite, (*self.vector(), self.variance))) or self.variance <= 0
                or self.vector() == (0, 0)):
            raise ValueError('invalid measurement model')
        if self.bias is not None and not isinstance(self.bias, Bias):
            object.__setattr__(self, 'bias', coerce_bias(self.bias))
        elif self.bias is None and self.bias_estimate is not None:
            prior = Bias(
                self.bias_estimate,
                self.bias_variance if self.bias_variance is not None else None,
                uncertainty=self.bias_uncertainty)
            object.__setattr__(self, 'bias', prior)

    def vector(self):
        return self.position_gain, self.velocity_gain
