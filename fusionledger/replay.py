from .assimilate import assimilate
from .biasfilter import replay_biased
from .ordering import ordered

def replay(initial, events, sensors, motion, threshold, biases=None):
    if biases:
        return replay_biased(initial, events, sensors, motion, threshold, biases)
    frames = []
    state = initial
    for event in ordered(events, sensors, initial.time):
        frame = assimilate(state, event, sensors[event.sensor], motion, threshold)
        frames.append(frame)
        state = frame.posterior
    return tuple(frames)
