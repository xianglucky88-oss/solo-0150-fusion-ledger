from dataclasses import dataclass
from math import isfinite, sqrt

@dataclass(frozen=True)
class PositionBand:
    time: int
    low: float
    center: float
    high: float

def interval(state, sigma=1.96):
    if not isfinite(sigma) or sigma <= 0:
        raise ValueError('invalid confidence multiplier')
    radius = sqrt(state.covariance.xx) * sigma
    return PositionBand(state.time, state.position-radius, state.position, state.position+radius)
