from dataclasses import dataclass
from .frame import Frame
from .state import State

@dataclass(frozen=True)
class Revision:
    number: int
    frames: tuple
    initial: State
    inspection: object = None
    confirmations: tuple = ()

    @property
    def latest(self):
        return self.frames[-1].posterior if self.frames else self.initial

    @property
    def measurement_frames(self):
        return tuple(frame for frame in self.frames if isinstance(frame, Frame))

    @property
    def confirmation_frames(self):
        from .frame import ConfirmationFrame
        return tuple(frame for frame in self.frames if isinstance(frame, ConfirmationFrame))
