from dataclasses import dataclass
from .bias import BiasEstimate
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
    bias: BiasEstimate | None = None

    @property
    def bias_estimate(self) -> BiasEstimate | None:
        """The sensor's contemporaneous bias estimate/uncertainty snapshot."""
        return self.bias

    @property
    def bias_state(self) -> BiasEstimate | None:
        return self.bias
