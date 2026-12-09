from dataclasses import dataclass
from math import isfinite
from .timebase import tick

ABOVE = 'above'
BELOW = 'below'
DIRECTIONS = (ABOVE, BELOW)


@dataclass(frozen=True)
class Inspection:
    """Warning line, crossing side and the strictly ordered inspection times."""
    line: float
    direction: str
    times: tuple[int, ...]

    def __post_init__(self):
        if not isfinite(self.line):
            raise ValueError('warning line must be finite')
        if self.direction not in DIRECTIONS:
            raise ValueError('crossing direction must be above or below')
        times = tuple(self.times)
        if not times:
            raise ValueError('inspection schedule needs at least one time')
        if any(type(value) is not int for value in times):
            raise ValueError('inspection times must be integers')
        if any(tick(value) is None for value in times):
            raise ValueError('inspection time outside supported range')
        if len(set(times)) != len(times) or list(times) != sorted(times):
            raise ValueError('inspection times must be unique and ordered')
        object.__setattr__(self, 'times', times)

    def crossing_side(self):
        return self.direction == ABOVE

    def tail_mass(self, mean, variance):
        """Probability that the position lies strictly on the crossing side."""
        from .gaussian import phi_cdf, tail_probability
        from math import sqrt
        standardized = (self.line - mean) / sqrt(variance)
        return tail_probability(standardized) if self.crossing_side() else phi_cdf(standardized)


@dataclass(frozen=True)
class Confirmation:
    """Cumulative statement: by ``time`` a crossing had (not) happened."""
    key: str
    time: int
    crossed: bool

    def __post_init__(self):
        tick(self.time)
        if not isinstance(self.key, str) or not self.key:
            raise ValueError('invalid confirmation key')
        if not isinstance(self.crossed, bool):
            raise ValueError('confirmation conclusion must be a boolean')
