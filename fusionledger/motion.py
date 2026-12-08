from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Motion:
    spectral_density: float

    def __post_init__(self):
        if not isfinite(self.spectral_density) or self.spectral_density < 0:
            raise ValueError('invalid process spectral density')
