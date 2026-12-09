from .frame import Frame, ResetFrame
from .gate import gate_threshold
from .ledger_edit import replace_events
from .registry import registry
from .replay import replay
from .revision import Revision
from .segment import merge_reports


def assemble(frames, initial, number):
    """Split trailing scheduled resets from observed frames into a revision.

    A reset is pending only when it is registered strictly after the last
    ordinary reading; resets at or before the observed tip stay in the
    trajectory even when they happen to be the final frame.
    """
    last_measurement = -1
    for index, frame in enumerate(frames):
        if isinstance(frame, Frame):
            last_measurement = index
    observed = tuple(frames[:last_measurement + 1])
    scheduled = tuple(frame for frame in frames[last_measurement + 1:]
                      if isinstance(frame, ResetFrame))
    tip = observed[-1].posterior if observed else initial
    for frame in scheduled:
        if frame.event.time <= tip.time:
            raise ValueError('scheduled reset must follow the observed tip')
    return Revision(number, observed, initial, scheduled)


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
        # Full replay and validation run before any state is published, so an
        # invalid revision (bad sensor, duplicate reset instant, ...) rolls back.
        frames = replay(self._initial, proposed.values(), self._sensors,
                        self._motion, self._threshold)
        newest = assemble(frames, self._initial, self._revision.number + 1)
        self._events, self._revision = proposed, newest
        return newest

    def ingest(self, reports):
        """Publish one revision from per-segment inference reports."""
        newest = merge_reports(self._initial, tuple(reports), self._motion,
                               number=self._revision.number + 1)
        self._events = {}
        self._revision = newest
        return newest
