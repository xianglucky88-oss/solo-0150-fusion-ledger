from .matrix2 import add, apply, product, transpose
from .noise import process_noise
from .state import State
from .timebase import elapsed
from .transition import transition
from .uncertainty import Covariance

def predict(state, end, motion):
    if elapsed(state.time, end) == 0:
        return state
    delta = elapsed(state.time, end)
    f = transition(delta)
    cov = product(product(f, state.covariance.matrix()), transpose(f))
    return State(end, *apply(f, state.vector()), Covariance.symmetric(add(cov, process_noise(delta, motion))))
