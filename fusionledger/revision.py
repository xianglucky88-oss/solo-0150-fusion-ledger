from dataclasses import dataclass
from .frame import Frame, ResetFrame
from .state import State

@dataclass(frozen=True)
class Revision:
    number: int
    frames: tuple[Frame | ResetFrame, ...]
    initial: State
    schedule: tuple[ResetFrame, ...] = ()

    @property
    def latest(self):
        """Posterior at the latest observed instant; scheduled resets stay pending."""
        return self.frames[-1].posterior if self.frames else self.initial
