"""Assimilate a cumulative inspection confirmation into a Gaussian state.

A confirmation constrains the scalar position to one side of the warning
line, so the position becomes a truncated normal with closed-form moments.
Conditioning the joint (position, velocity) Gaussian on that one-sided event
keeps the same cross-covariance structure: means shift along the regression
direction P[:,x]/P_xx while every covariance entry is rescaled by the ratio of
the truncated variance to the original position variance.
"""
from .gaussian import truncate_above, truncate_below
from .state import State
from .uncertainty import Covariance


def incorporate(state, inspection, crossed):
    above_line = inspection.crossing_side()
    on_crossing_side = crossed
    if above_line == on_crossing_side:
        mean, variance, _ = truncate_above(state.position, state.covariance.xx, inspection.line)
    else:
        mean, variance, _ = truncate_below(state.position, state.covariance.xx, inspection.line)
    covariance = state.covariance
    ratio = variance / covariance.xx
    delta = mean - state.position
    regression = covariance.xv / covariance.xx
    return State(state.time,
                 state.position + delta,
                 state.velocity + regression * delta,
                 Covariance(covariance.xx * ratio,
                            covariance.xv * ratio,
                            covariance.vv * ratio))
