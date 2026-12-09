from .assimilate import assimilate
from .event import Reset
from .ordering import ordered
from .reset import apply_reset


def step(state, event, sensors, motion, threshold):
    """Process one ordered event, returning its published frame."""
    if isinstance(event, Reset):
        return apply_reset(state, event, motion)
    return assimilate(state, event, sensors[event.sensor], motion, threshold)


def replay(initial, events, sensors, motion, threshold):
    """Deterministically replay every event of one segment against an initial state."""
    frames = []
    state = initial
    for event in ordered(events, sensors, initial.time):
        frame = step(state, event, sensors, motion, threshold)
        frames.append(frame)
        state = frame.posterior
    return tuple(frames)
