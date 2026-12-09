from .assimilate import assimilate
from .confirm import incorporate
from .frame import ConfirmationFrame
from .gaussian import phi_cdf, tail_probability
from .inspection import Confirmation
from .ordering import ordered
from .predict import predict
from math import sqrt


def _retained_mass(state, inspection, crossed):
    standardized = (inspection.line - state.position) / sqrt(state.covariance.xx)
    crossing_side = tail_probability(standardized) if inspection.crossing_side() else phi_cdf(standardized)
    return crossing_side if crossed else 1 - crossing_side


def replay(initial, events, sensors, motion, threshold, inspection=None, confirmations=()):
    """Replay measurements and, when scheduled, cumulative inspection evidence.

    Confirmations are processed at their inspection time.  Measurements at the
    same timestamp run first so that the freshest readings feed the prediction
    reviewed by the inspector.
    """
    ordered_measurements = ordered(events, sensors, initial.time)
    if inspection is None:
        if confirmations:
            raise ValueError('session has no inspection schedule')
        frames = []
        state = initial
        for event in ordered_measurements:
            frame = assimilate(state, event, sensors[event.sensor], motion, threshold)
            frames.append(frame)
            state = frame.posterior
        return tuple(frames)

    scheduled = set(inspection.times)
    entries = [(event.time, 0, sensors[event.sensor].priority, event.key, event)
               for event in ordered_measurements]
    for record in confirmations:
        if not isinstance(record, Confirmation) or record.time not in scheduled:
            raise ValueError('confirmation time is not an inspection')
        entries.append((record.time, 1, 0, record.key, record))
    entries.sort(key=lambda entry: entry[:4])

    frames = []
    state = initial
    for _, _, _, _, item in entries:
        if isinstance(item, Confirmation):
            predicted = predict(state, item.time, motion)
            retained = _retained_mass(predicted, inspection, item.crossed)
            posterior = incorporate(predicted, inspection, item.crossed)
            frames.append(ConfirmationFrame(item.time, item, predicted, posterior, retained, item.crossed))
            state = posterior
        else:
            frame = assimilate(state, item, sensors[item.sensor], motion, threshold)
            frames.append(frame)
            state = frame.posterior
    return tuple(frames)
