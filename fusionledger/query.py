"""Traceable engineer queries over a published revision."""
from dataclasses import dataclass
from .frame import Frame, ResetFrame
from .interval import interval
from .forecast import forecast_state
from .smoother import smooth
from .timebase import elapsed


@dataclass(frozen=True)
class Adoption:
    key: str
    time: int
    sensor: str
    accepted: bool
    residual: float
    energy: float


def adoption_for(revision, key):
    """Return the gating conclusion adopted for one registered reading."""
    for frame in revision.frames:
        if isinstance(frame, Frame) and frame.event.key == key:
            return Adoption(frame.event.key, frame.event.time,
                            frame.event.sensor, frame.accepted,
                            frame.info.residual, frame.info.energy())
    raise KeyError(f'no published reading with key {key!r}')


def state_at(revision, motion, time):
    """Position, velocity and uncertainty at ``time``.

    Times up to the observed tip answer from the fixed-interval smoothing
    (full historical look-back).  Later times forecast from the tip and fold
    in every scheduled reset registered up to the queried instant.
    """
    elapsed(revision.initial.time, time)
    if time <= revision.latest.time:
        for state in reversed(smooth(revision)):
            if state.time == time:
                return state
        raise KeyError(f'no trajectory entry at time {time}')
    return forecast_state(revision, motion, time)


def bands_at(revision, motion, time, sigma=1.96):
    return interval(state_at(revision, motion, time), sigma)


def resets(revision):
    """All effective resets in event order, including pending scheduled ones."""
    published = tuple(frame.event for frame in revision.frames
                      if isinstance(frame, ResetFrame))
    return published + tuple(frame.event for frame in revision.schedule)
