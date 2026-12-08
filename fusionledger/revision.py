from dataclasses import dataclass
from .frame import Frame
from .state import State

@dataclass(frozen=True)
class Revision:
    number: int
    frames: tuple[Frame, ...]
    initial: State

    @property
    def latest(self):
        return self.frames[-1].posterior if self.frames else self.initial
