from dataclasses import dataclass
from math import isfinite, sqrt

@dataclass(frozen=True)
class Covariance:
    xx: float
    xv: float
    vv: float

    def __post_init__(self):
        if not all(map(isfinite, (self.xx, self.xv, self.vv))) or self.xx <= 0 or self.vv <= 0:
            raise ValueError('covariance requires finite positive diagonal')
        if abs(self.xv) / sqrt(self.xx) >= sqrt(self.vv):
            raise ValueError('covariance must be positive definite')

    def matrix(self):
        return ((self.xx, self.xv), (self.xv, self.vv))

    @classmethod
    def symmetric(cls, matrix):
        return cls(matrix[0][0], matrix[0][1] / 2 + matrix[1][0] / 2, matrix[1][1])
