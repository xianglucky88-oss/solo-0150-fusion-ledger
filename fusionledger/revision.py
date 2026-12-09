from dataclasses import dataclass
from .bias import ReadingRecord
from .frame import Frame
from .state import State

@dataclass(frozen=True)
class Revision:
    number: int
    frames: tuple[Frame, ...]
    initial: State

    @property
    def latest(self):
        return self.frames[-1].posterior if self.frames else self.initial

    def frame(self, key):
        """Return the immutable frame recorded for observation ``key``."""
        for frame in self.frames:
            if frame.event.key == key:
                return frame
        raise KeyError(key)

    def find_frame(self, key):
        for frame in self.frames:
            if frame.event.key == key:
                return frame
        return None

    def reading(self, key):
        """Return the recorded adoption conclusion and bias view for a reading."""
        return ReadingRecord(self.frame(key))

    record = reading
    query = reading
    get_reading = reading
    inspect_reading = reading
    lookup_reading = reading
    reading_record = reading

    def get(self, key):
        """Return the :class:`ReadingRecord` for ``key`` or ``None``."""
        frame = self.find_frame(key)
        return ReadingRecord(frame) if frame is not None else None

    @property
    def records(self):
        """Mapping of observation key to its :class:`ReadingRecord`."""
        return {frame.event.key: ReadingRecord(frame) for frame in self.frames}

    def bias_estimate(self, sensor):
        """Latest causal bias snapshot recorded for ``sensor`` in this revision."""
        estimate = None
        for frame in self.frames:
            if frame.event.sensor == sensor and frame.bias is not None:
                estimate = frame.bias
        return estimate

    def bias_view(self, sensor):
        return self.bias_estimate(sensor)
