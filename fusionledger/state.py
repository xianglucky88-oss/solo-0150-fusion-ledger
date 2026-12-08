from dataclasses import dataclass
from math import isfinite
from .timebase import tick
from .uncertainty import Covariance

@dataclass(frozen=True)
class State:
    time: int
    position: float
    velocity: float
    covariance: Covariance

    def __post_init__(self):
        tick(self.time)
        if not isfinite(self.position) or not isfinite(self.velocity) or not isinstance(self.covariance, Covariance):
            raise ValueError('invalid state')

    def vector(self):
        return self.position, self.velocity
