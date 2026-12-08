from .gate import gate_threshold
from .ledger_edit import replace_events
from .registry import registry
from .replay import replay
from .revision import Revision

class Journal:
    """Single-owner in-memory journal; a failed replay leaves revision unchanged."""
    def __init__(self, initial, motion, sensors, threshold=9.0):
        self._motion = motion
        self._sensors = registry(sensors)
        self._threshold = gate_threshold(threshold)
        self._initial = initial
        self._events = {}
        self._revision = Revision(0, (), initial)

    @property
    def current(self):
        return self._revision

    def edit(self, updates=(), *, remove=()):
        proposed = replace_events(self._events, updates, remove)
        if proposed == self._events:
            return self._revision
        frames = replay(self._initial, proposed.values(), self._sensors, self._motion, self._threshold)
        newest = Revision(self._revision.number + 1, frames, self._initial)
        self._events, self._revision = proposed, newest
        return newest
