from .matrix2 import add, apply, product, transpose
from .solvable import right_solve
from .state import State
from .timebase import elapsed
from .transition import transition
from .uncertainty import Covariance
from .vector2 import minus, plus

def backstep(current, next_prior, next_smoothed):
    if current.time == next_prior.time:
        return next_smoothed
    f = transition(elapsed(current.time, next_prior.time))
    gain = right_solve(product(current.covariance.matrix(), transpose(f)), next_prior.covariance)
    change = minus(next_smoothed.vector(), next_prior.vector())
    delta = add(next_smoothed.covariance.matrix(), next_prior.covariance.matrix(), -1)
    cov = add(current.covariance.matrix(), product(product(gain, delta), transpose(gain)))
    return State(current.time, *plus(current.vector(), apply(gain, change)), Covariance.symmetric(cov))
