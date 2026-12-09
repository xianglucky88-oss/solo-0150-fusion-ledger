"""Velocity handover resets.

A reset keeps the propagated position (and its uncertainty) but replaces the
velocity marginal by an independently registered Gaussian.  The post-reset
velocity is therefore independent of the pre-reset trajectory and of later
motion disturbances.
"""
from .frame import ResetFrame
from .matrix2 import add, apply, product, transpose
from .predict import predict
from .solvable import right_solve
from .state import State
from .timebase import elapsed
from .transition import transition
from .uncertainty import Covariance
from .vector2 import minus, plus


def apply_reset(state, event, motion):
    """Propagate to the reset instant, then snap the velocity marginal."""
    predicted = predict(state, event.time, motion)
    cov = predicted.covariance
    posterior = State(predicted.time, predicted.position, event.velocity,
                      Covariance(cov.xx, 0.0, event.deviation * event.deviation))
    return ResetFrame(event, predicted, posterior)


def reset_backstep(current, next_prior, next_posterior, next_smoothed):
    """RTS back-step across a reset boundary onto ``current``.

    The equivalent reset transition is
    ``[x; v]_new = [[1, 0], [0, 0]] [x; v]_prior + [0; v_registered]``.
    Only the position channel connects the two regimes, so the back-step
    fuses a standard prediction gain with the mask ``H = diag(1, 0)``:
    post-reset velocity information never reaches the pre-reset history,
    while later position readings still correct it.
    """
    if current.time != next_prior.time:
        f = transition(elapsed(current.time, next_prior.time))
        predict_gain = right_solve(product(current.covariance.matrix(), transpose(f)),
                                   next_prior.covariance)
    else:
        predict_gain = right_solve(current.covariance.matrix(), next_prior.covariance)

    h = ((1.0, 0.0), (0.0, 0.0))
    # Snap RTS gain G = P_prior H' S^-1.  ``right_solve(X, P)`` returns
    # X P^-1, so pass X = P_prior H' and S = the post-reset covariance.
    snap_gain = right_solve(product(next_prior.covariance.matrix(), transpose(h)),
                            next_posterior.covariance)
    gain = product(predict_gain, snap_gain)
    change = tuple(minus(next_smoothed.vector(), next_posterior.vector()))
    change = (change[0], 0.0)
    delta = next_smoothed.covariance.matrix()
    delta = ((delta[0][0] - next_posterior.covariance.xx, 0.0), (0.0, 0.0))
    cov = add(current.covariance.matrix(),
              product(product(gain, delta), transpose(gain)))
    return State(current.time,
                 *plus(current.vector(), apply(gain, change)),
                 Covariance.symmetric(cov))
