from dataclasses import dataclass
from .event import Measurement, Reset
from .innovation import Innovation
from .state import State

@dataclass(frozen=True)
class Frame:
    event: Measurement
    predicted: State
    posterior: State
    info: Innovation
    accepted: bool

@dataclass(frozen=True)
class ResetFrame:
    """A handover reset applied to the trajectory.

    ``predicted`` is the state propagated up to the reset instant from the
    pre-reset trajectory.  The posterior keeps the position continuous while
    the velocity becomes an independent Gaussian registered in the field.
    """
    event: Reset
    predicted: State
    posterior: State
