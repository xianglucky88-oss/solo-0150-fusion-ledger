from collections import Counter

def gate_counts(revision):
    counts = Counter((frame.event.sensor, frame.accepted) for frame in revision.frames)
    return tuple(sorted(counts.items()))
