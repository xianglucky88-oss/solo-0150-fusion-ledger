from .assimilate import assimilate
from .ordering import ordered

def replay(initial, events, sensors, motion, threshold):
    frames = []
    state = initial
    for event in ordered(events, sensors, initial.time):
        frame = assimilate(state, event, sensors[event.sensor], motion, threshold)
        frames.append(frame)
        state = frame.posterior
    return tuple(frames)
