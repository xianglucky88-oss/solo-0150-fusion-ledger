"""Inspection crossing analysis for a published revision.

For every scheduled inspection the revision reports the probability that the
device is, for the first time, strictly on the crossing side of the warning
line at that inspection, together with the probability that it has never
crossed by the last inspection.  Confirmations adopted in the revision act as
hard cumulative constraints and pin those probabilities to zero or one.
"""
from dataclasses import dataclass
from math import sqrt

from .gaussian import phi_cdf, tail_probability
from .predict import predict


@dataclass(frozen=True)
class InspectionOutcome:
    time: int
    first_crossing_probability: float
    survival_probability: float
    confirmed: object


def _marginal_mass(state, inspection):
    standardized = (inspection.line - state.position) / sqrt(state.covariance.xx)
    if inspection.crossing_side():
        return tail_probability(standardized)
    return phi_cdf(standardized)


def _state_at(revision, motion, time):
    """Belief at ``time`` built only from frames strictly earlier than it."""
    state = revision.initial
    for frame in revision.frames:
        if frame.time >= time:
            break
        state = frame.posterior
    if state.time < time:
        state = predict(state, time, motion)
    return state


def _confirmation_map(revision):
    return {frame.time: frame for frame in revision.confirmation_frames}


def inspection_report(revision, motion):
    inspection = revision.inspection
    if inspection is None:
        raise ValueError('revision has no inspection schedule')
    confirmations = _confirmation_map(revision)
    outcomes = []
    survival = 1.0
    for time in inspection.times:
        frame = confirmations.get(time)
        if frame is not None and frame.crossed:
            first = survival
            survival = 0.0
            confirmed = True
        elif frame is not None:
            # A cumulative "not crossed" confirmation sets this inspection's
            # crossing mass to zero while preserving the accumulated survival.
            first = 0.0
            confirmed = False
        else:
            state = _state_at(revision, motion, time)
            crossing_mass = _marginal_mass(state, inspection)
            first = survival * crossing_mass
            survival = survival * (1 - crossing_mass)
            confirmed = None
        outcomes.append(InspectionOutcome(time, first, survival, confirmed))
    return tuple(outcomes)


def still_uncrossed_probability(revision, motion):
    report = inspection_report(revision, motion)
    return report[-1].survival_probability if report else 1.0
