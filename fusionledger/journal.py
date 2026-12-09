from dataclasses import replace

from .bias import Bias, coerce_bias, coerce_bias_specs
from .gate import gate_threshold
from .ledger_edit import replace_events
from .registry import registry
from .replay import replay
from .revision import Revision

class Journal:
    """Single-owner in-memory journal; a failed replay leaves revision unchanged."""
    def __init__(self, initial, motion, sensors, threshold=9.0, biases=None, *,
                 bias=None, bias_priors=None, bias_registry=None,
                 calibrations=None, calibration=None, bias_models=None,
                 zero_biases=None):
        self._motion = motion
        self._sensors = registry(sensors)
        self._threshold = gate_threshold(threshold)
        self._initial = initial
        self._bias_specs = coerce_bias_specs(
            self._sensors.values(), biases, bias, bias_priors, bias_registry,
            calibrations, calibration, bias_models, zero_biases)
        # Registrations may name sensors not present in the catalog? No: every
        # biased sensor must be one of the session's registered sensors.
        unknown = set(self._bias_specs) - set(self._sensors)
        if unknown:
            raise ValueError(f'bias registered for unknown sensor {sorted(unknown)!r}')
        self._events = {}
        self._revision = Revision(0, (), initial)
        self._history = [self._revision]

    @property
    def current(self):
        return self._revision

    @property
    def revisions(self):
        """Every published immutable revision, oldest first."""
        return tuple(self._history)

    @property
    def biases(self):
        """Registered pre-session zero-bias priors by sensor name."""
        return dict(self._bias_specs)

    @property
    def bias_priors(self):
        return dict(self._bias_specs)

    @property
    def records(self):
        """Reading records (adoption + bias) of the current revision by key."""
        return self._revision.records

    def register_bias(self, sensor, estimate=None, variance=None, *,
                      bias=None, uncertainty=None, std=None):
        """Register (or replace) the pre-session zero-bias prior for a sensor.

        Must be called before the session's readings are replayed; the next
        ``edit`` replays the whole history with the registration.
        """
        if sensor not in self._sensors:
            raise ValueError(f'bias registered for unknown sensor {sensor!r}')
        if bias is not None:
            prior = coerce_bias(bias)
        else:
            if estimate is None:
                raise ValueError('bias registration requires an estimate')
            prior = Bias(estimate, variance, uncertainty=uncertainty, std=std)
        self._bias_specs[sensor] = prior
        self._sensors[sensor] = replace(self._sensors[sensor], bias=prior)
        return prior

    add_bias = register_bias
    set_bias = register_bias
    declare_bias = register_bias
    register_calibration = register_bias

    def edit(self, updates=(), *, remove=()):
        proposed = replace_events(self._events, updates, remove)
        if proposed == self._events:
            return self._revision
        frames = replay(self._initial, proposed.values(), self._sensors,
                        self._motion, self._threshold, self._bias_specs)
        newest = Revision(self._revision.number + 1, frames, self._initial)
        self._events, self._revision = proposed, newest
        self._history.append(newest)
        return newest

    def frame(self, key):
        """Frame of ``key`` in the current revision."""
        return self._revision.frame(key)

    def reading(self, key):
        """Adoption conclusion and contemporaneous bias estimate for a reading."""
        return self._revision.reading(key)

    record = reading
    query = reading
    get_reading = reading
    inspect_reading = reading
    lookup_reading = reading
    reading_record = reading

    def get(self, key):
        """Return the current revision's :class:`ReadingRecord` or ``None``."""
        return self._revision.get(key)

    def bias_estimate(self, sensor):
        """Latest causal bias snapshot for ``sensor`` in the current revision."""
        return self._revision.bias_estimate(sensor)

    def bias_view(self, sensor):
        return self._revision.bias_estimate(sensor)


def register_bias(journal, sensor, estimate=None, variance=None, *,
                  bias=None, uncertainty=None, std=None):
    """Module-level helper mirroring :meth:`Journal.register_bias`."""
    return journal.register_bias(sensor, estimate, variance, bias=bias,
                                 uncertainty=uncertainty, std=std)


# A bias-aware session is just a Journal carrying registered prior(s); these
# aliases document that entry point for callers that prefer the explicit name.
BiasJournal = Journal
CalibratedJournal = Journal
