from .evidence import replace_confirmations, validate_confirmations
from .gate import gate_threshold
from .ledger_edit import replace_events
from .registry import registry
from .replay import replay
from .revision import Revision

class Journal:
    """Single-owner in-memory journal; a failed replay leaves revision unchanged."""
    def __init__(self, initial, motion, sensors, threshold=9.0, inspection=None):
        self._motion = motion
        self._sensors = registry(sensors)
        self._threshold = gate_threshold(threshold)
        self._initial = initial
        self._inspection = inspection
        self._events = {}
        self._confirmations = {}
        self._revision = Revision(0, (), initial, inspection, ())

    @property
    def current(self):
        return self._revision

    @property
    def inspection(self):
        return self._inspection

    def edit(self, updates=(), *, remove=(), confirmations=(), withdraw=()):
        proposed = replace_events(self._events, updates, remove)
        proposed_evidence = replace_confirmations(self._confirmations, confirmations, withdraw)
        ordered_evidence = validate_confirmations(proposed_evidence.values(), self._inspection)
        if (proposed == self._events and proposed_evidence == self._confirmations):
            return self._revision
        frames = replay(self._initial, proposed.values(), self._sensors, self._motion,
                        self._threshold, self._inspection, ordered_evidence)
        newest = Revision(self._revision.number + 1, frames, self._initial,
                          self._inspection, tuple(record.key for record in ordered_evidence))
        self._events, self._confirmations, self._revision = proposed, proposed_evidence, newest
        return newest
