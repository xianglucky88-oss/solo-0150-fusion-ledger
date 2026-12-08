from .interval import interval
from .smoother import smooth

def smoothed_bands(revision, sigma=1.96):
    """Export unique observation times after all same-time updates."""
    states = {state.time: state for state in smooth(revision)}
    return tuple(interval(state, sigma) for state in states.values())
