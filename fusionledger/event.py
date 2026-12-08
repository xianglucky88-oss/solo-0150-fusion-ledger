from dataclasses import dataclass
from math import isfinite
from .timebase import tick

@dataclass(frozen=True)
class Measurement:
    key: str
    time: int
    sensor: str
    value: float

    def __post_init__(self):
        tick(self.time)
        if any(not isinstance(item, str) or not item for item in (self.key, self.sensor)) or not isfinite(self.value):
            raise ValueError('invalid measurement')
