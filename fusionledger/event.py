from dataclasses import dataclass
from math import isfinite
from .timebase import tick

@dataclass(frozen=True)
class Event:
    """Common base for ledger entries; every entry carries a unique edit key."""
    key: str
    time: int

    def __post_init__(self):
        tick(self.time)
        if not isinstance(self.key, str) or not self.key:
            raise ValueError('invalid event identity')

@dataclass(frozen=True)
class Measurement(Event):
    sensor: str = ''
    value: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.sensor, str) or not self.sensor or not isfinite(self.value):
            raise ValueError('invalid measurement')

@dataclass(frozen=True)
class Reset(Event):
    """Field-registered handover reset: new velocity with a positive standard deviation."""
    velocity: float = 0.0
    deviation: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if not isfinite(self.velocity) or not isfinite(self.deviation) or self.deviation <= 0:
            raise ValueError('reset requires a finite velocity and a positive standard deviation')
