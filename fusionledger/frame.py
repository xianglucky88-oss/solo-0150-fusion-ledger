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
