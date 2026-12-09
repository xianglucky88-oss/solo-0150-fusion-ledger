from dataclasses import dataclass
from .frame import ResetFrame
from .reset import reset_backstep
from .backstep import backstep


@dataclass(frozen=True)
class _Step:
    time: int
    predicted: object
    posterior: object
    is_reset: bool


def fold(frames):
    """Collapse frames sharing a timestamp onto one step.

    The retained step keeps the first frame's predicted state (the RTS
    back-step needs the transition into the instant) and the last frame's
    posterior after every same-time update.
    """
    first = {}
    last = {}
    order = []
    for frame in frames:
        time = frame.event.time
        if time not in first:
            first[time] = frame
            order.append(time)
        last[time] = frame
    return tuple(
        _Step(time, first[time].predicted, last[time].posterior,
              isinstance(first[time], ResetFrame))
        for time in order
    )


def smooth(revision):
    """Fixed-interval smoothed states at unique observation times.

    Same-timestamp frames are folded onto their final posterior first, so a
    handover reset and its coincident readings produce a single trajectory
    entry.  Crossing a reset back-step propagates position information into
    the pre-reset history while never leaking post-reset velocity across the
    handover boundary.
    """
    steps = fold(revision.frames)
    if not steps:
        return ()
    output = [steps[-1].posterior]
    for index in range(len(steps)-2, -1, -1):
        next_step = steps[index + 1]
        current = steps[index]
        if next_step.is_reset:
            smoothed = reset_backstep(current.posterior,
                                      next_step.predicted,
                                      next_step.posterior, output[-1])
        else:
            smoothed = backstep(current.posterior,
                                next_step.predicted, output[-1])
        output.append(smoothed)
    return tuple(reversed(output))
