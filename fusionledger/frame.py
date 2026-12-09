from dataclasses import dataclass
from .event import Measurement
from .innovation import Innovation
from .state import State

@dataclass(frozen=True)
class Frame:
    event: Measurement
    predicted: State
    posterior: State
    info: Innovation
    accepted: bool
    confirmation: object = None

    @property
    def time(self):
        return self.event.time

@dataclass(frozen=True)
class ConfirmationFrame:
    time: int
    confirmation: object
    predicted: State
    posterior: State
    retained: float
    crossed: bool
