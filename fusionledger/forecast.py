from .interval import interval
from .predict import predict
from .reset import apply_reset
from .timebase import elapsed


def forecast_state(revision, motion, end):
    """Propagate the published tip to ``end``, honoring every scheduled reset
    whose registered instant is no later than the queried time."""
    elapsed(revision.latest.time, end)
    state = revision.latest
    for frame in revision.schedule:
        if frame.event.time > end or frame.event.time < state.time:
            continue
        state = apply_reset(state, frame.event, motion).posterior
    return predict(state, end, motion)


def forecast(revision, motion, times, sigma=1.96):
    return tuple(interval(forecast_state(revision, motion, end), sigma)
                 for end in times)
