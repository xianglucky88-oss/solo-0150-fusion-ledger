from collections import Counter
from .frame import Frame

def gate_counts(revision):
    counts = Counter((frame.event.sensor, frame.accepted)
                     for frame in revision.frames if isinstance(frame, Frame))
    return tuple(sorted(counts.items()))
