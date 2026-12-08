from dataclasses import dataclass
from math import isfinite, sqrt
from .matrix2 import apply
from .vector2 import dot

@dataclass(frozen=True)
class Innovation:
    residual: float
    variance: float
    projected: tuple[float, float]

    def energy(self):
        scaled = self.residual / sqrt(self.variance)
        return scaled * scaled

def innovation(state, event, sensor):
    h = sensor.vector()
    projected = apply(state.covariance.matrix(), h)
    residual = event.value - dot(h, state.vector())
    variance = dot(h, projected) + sensor.variance
    if not isfinite(residual) or not isfinite(variance) or variance <= 0:
        raise ValueError('innovation outside numerical range')
    return Innovation(residual, variance, projected)
