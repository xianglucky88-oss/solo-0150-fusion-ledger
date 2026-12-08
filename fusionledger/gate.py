from math import isfinite

def gate_threshold(value):
    if not isfinite(value) or value <= 0:
        raise ValueError('gate squared threshold must be finite and positive')
    return value

def admitted(innovation, threshold):
    return innovation.energy() <= threshold
