from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Sensor:
    name: str
    position_gain: float
    velocity_gain: float
    variance: float
    priority: int = 0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or type(self.priority) is not int:
            raise ValueError('invalid sensor identity')
        if (not all(map(isfinite, (*self.vector(), self.variance))) or self.variance <= 0
                or self.vector() == (0, 0)):
            raise ValueError('invalid measurement model')

    def vector(self):
        return self.position_gain, self.velocity_gain
