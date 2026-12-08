from .matrix2 import IDENTITY, add, outer, product, transpose
from .state import State
from .uncertainty import Covariance
from .vector2 import plus

def correct(state, sensor, info):
    gain = tuple(value / info.variance for value in info.projected)
    a = add(IDENTITY, outer(gain, sensor.vector()), -1)
    protected = product(product(a, state.covariance.matrix()), transpose(a))
    cov = Covariance.symmetric(add(protected, outer(gain, gain), sensor.variance))
    return State(state.time, *plus(state.vector(), tuple(k*info.residual for k in gain)), cov)
