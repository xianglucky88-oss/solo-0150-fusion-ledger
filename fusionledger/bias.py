"""Pre-session zero-bias priors and per-reading bias snapshots.

A sensor awaiting calibration carries one fixed unknown zero-bias ``b`` for
the whole session.  The registered prior is ``b ~ N(estimate, variance)``;
priors of different sensors are independent of each other and of the initial
trajectory.  Every accepted reading updates the joint belief; rejected readings
leave the belief untouched and therefore provide no estimation evidence.
"""
from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Any


class Bias:
    """Registered zero-bias prior ``N(estimate, variance)`` for one sensor.

    The positional second argument is a *variance*, matching
    :class:`fusionledger.sensor.Sensor` and :class:`fusionledger.uncertainty.Covariance`.
    A standard deviation may be supplied through the ``uncertainty``/``std``/
    ``sigma`` keyword, which is squared internally.
    """

    __slots__ = ("_estimate", "_variance")

    def __init__(self, estimate: float = 0.0, variance: float | None = None, *,
                 uncertainty: float | None = None, std: float | None = None,
                 sigma: float | None = None, mean: float | None = None):
        if mean is not None:
            estimate = mean
        spreads = [value for value in (variance, uncertainty, std, sigma) if value is not None]
        if len(spreads) > 1:
            raise ValueError('bias prior needs exactly one uncertainty specification')
        if variance is not None:
            resolved_variance = variance
        elif uncertainty is not None:
            resolved_variance = uncertainty * uncertainty
        elif std is not None:
            resolved_variance = std * std
        elif sigma is not None:
            resolved_variance = sigma * sigma
        else:
            resolved_variance = 1.0
        estimate = float(estimate)
        resolved_variance = float(resolved_variance)
        if not isfinite(estimate) or not isfinite(resolved_variance) or resolved_variance <= 0:
            raise ValueError('invalid bias prior')
        self._estimate = estimate
        self._variance = resolved_variance

    @classmethod
    def from_uncertainty(cls, estimate: float, uncertainty: float) -> "Bias":
        """Build a prior where ``uncertainty`` is the standard deviation."""
        return cls(estimate, uncertainty=uncertainty)

    @property
    def estimate(self) -> float:
        return self._estimate

    @property
    def mean(self) -> float:
        return self._estimate

    @property
    def value(self) -> float:
        return self._estimate

    @property
    def variance(self) -> float:
        return self._variance

    @property
    def uncertainty(self) -> float:
        """Standard deviation of the bias prior."""
        return sqrt(self._variance)

    @property
    def std(self) -> float:
        return self.uncertainty

    @property
    def sigma(self) -> float:
        return self.uncertainty

    @property
    def covariance(self) -> float:
        """Scalar bias covariance (variance)."""
        return self._variance

    def as_tuple(self) -> tuple[float, float]:
        return self._estimate, self._variance

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, Bias):
            return self._estimate == other._estimate and self._variance == other._variance
        if isinstance(other, (tuple, list)) and len(other) == 2:
            return (self._estimate, self._variance) == (float(other[0]), float(other[1]))
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self._estimate, self._variance))

    def __getitem__(self, index: int) -> float:
        return (self._estimate, self._variance)[index]

    def __iter__(self):
        return iter((self._estimate, self._variance))

    def __len__(self) -> int:
        return 2

    def __repr__(self) -> str:
        return f'Bias(estimate={self._estimate!r}, variance={self._variance!r})'


@dataclass(frozen=True)
class BiasEstimate:
    """The bias belief recorded at one reading for that reading's sensor.

    This is the causal (filter-time) posterior snapshot stored on a
    :class:`fusionledger.frame.Frame`; later smoothing never rewrites it.
    """

    sensor: str
    estimate: float
    variance: float

    def __post_init__(self):
        if (not isinstance(self.sensor, str) or not self.sensor
                or not isfinite(self.estimate) or not isfinite(self.variance)
                or self.variance <= 0):
            raise ValueError('invalid bias estimate')

    @property
    def mean(self) -> float:
        return self.estimate

    @property
    def value(self) -> float:
        return self.estimate

    @property
    def uncertainty(self) -> float:
        return sqrt(self.variance)

    @property
    def std(self) -> float:
        return self.uncertainty

    @property
    def sigma(self) -> float:
        return self.uncertainty

    @property
    def covariance(self) -> float:
        """Scalar posterior bias covariance (variance)."""
        return self.variance

    def __getitem__(self, index: int) -> float:
        return (self.estimate, self.variance)[index]

    def __iter__(self):
        return iter((self.estimate, self.variance))

    def __len__(self) -> int:
        return 2

    def as_dict(self) -> dict[str, float | str]:
        return {'sensor': self.sensor, 'estimate': self.estimate,
                'variance': self.variance, 'uncertainty': self.uncertainty}


@dataclass(frozen=True)
class ReadingRecord:
    """Everything an engineer sees when looking up one recorded reading.

    ``accepted`` is the adoption conclusion reached while replaying the
    revision; ``bias`` is that reading's own sensor bias estimate and
    uncertainty at the time (``None`` for sensors without a registered prior).
    """

    frame: Any

    @property
    def event(self) -> Any:
        return self.frame.event

    @property
    def key(self) -> str:
        return self.frame.event.key

    @property
    def time(self) -> int:
        return self.frame.event.time

    @property
    def sensor(self) -> str:
        return self.frame.event.sensor

    @property
    def value(self) -> float:
        return self.frame.event.value

    @property
    def accepted(self) -> bool:
        return self.frame.accepted

    @property
    def adopted(self) -> bool:
        return self.frame.accepted

    @property
    def conclusion(self) -> str:
        return 'accepted' if self.frame.accepted else 'rejected'

    @property
    def bias(self) -> BiasEstimate | None:
        return self.frame.bias

    @property
    def bias_estimate(self) -> BiasEstimate | None:
        return self.frame.bias

    @property
    def info(self) -> Any:
        return self.frame.info

    @property
    def predicted(self) -> Any:
        return self.frame.predicted

    @property
    def posterior(self) -> Any:
        return self.frame.posterior

    def as_dict(self) -> dict[str, Any]:
        return {
            'key': self.key,
            'time': self.time,
            'sensor': self.sensor,
            'value': self.value,
            'accepted': self.accepted,
            'conclusion': self.conclusion,
            'bias': self.bias.as_dict() if self.bias is not None else None,
        }


def coerce_bias(value: Any) -> Bias | None:
    """Normalize a registration value into a :class:`Bias`.

    Accepted forms: a :class:`Bias`, a ``(estimate, variance)`` pair, or a
    mapping carrying ``estimate``/``mean``/``value`` and either
    ``variance``/``covariance`` or ``uncertainty``/``std``/``sigma`` (the
    latter three are standard deviations).
    """
    if value is None or isinstance(value, Bias):
        return value
    if isinstance(value, BiasEstimate):
        return Bias(value.estimate, value.variance)
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError('bias registration must be (estimate, variance)')
        return Bias(float(value[0]), float(value[1]))
    if isinstance(value, dict):
        estimate = value.get('estimate', value.get('mean', value.get('value', 0.0)))
        if value.get('variance') is not None:
            return Bias(float(estimate), float(value['variance']))
        if value.get('covariance') is not None:
            return Bias(float(estimate), float(value['covariance']))
        for spread_key in ('uncertainty', 'std', 'sigma', 'standard_deviation'):
            if value.get(spread_key) is not None:
                return Bias.from_uncertainty(float(estimate), float(value[spread_key]))
        return Bias(float(estimate))
    raise ValueError('invalid bias registration')


def coerce_bias_specs(sensors: Any, extra: Any = None, *aliases: Any) -> dict[str, Bias]:
    """Build the ``sensor name -> prior`` map from sensors and Journal kwargs."""
    specs: dict[str, Bias] = {}
    for sensor in sensors:
        bias = getattr(sensor, 'bias', None)
        if bias is not None:
            specs[sensor.name] = coerce_bias(bias)
    for mapping in (extra, *aliases):
        if not mapping:
            continue
        if isinstance(mapping, dict):
            items = mapping.items()
        elif isinstance(mapping, (tuple, list)):
            items = ((item[0], item[1]) if isinstance(item, (tuple, list)) else
                     (getattr(item, 'name', None), item) for item in mapping)
        else:
            raise ValueError('bias registrations must be a mapping by sensor name')
        for name, registration in items:
            if not isinstance(name, str) or not name:
                raise ValueError('invalid bias sensor name')
            prior = coerce_bias(registration)
            if name in specs and specs[name] != prior:
                raise ValueError(f'conflicting bias registration for sensor {name!r}')
            specs[name] = prior
    return specs


# Compatibility aliases for the vocabulary used across the ledger API.
ZeroBias = Bias
BiasPrior = Bias
BiasModel = Bias
BiasState = BiasEstimate
BiasRecord = BiasEstimate
ReadingView = ReadingRecord
ObservationRecord = ReadingRecord


def zero_bias(estimate: float = 0.0, variance: float = 1.0) -> Bias:
    """Explicit constructor for a registered fixed zero-bias prior."""
    return Bias(estimate, variance)


def reading_record(source: Any, key: str) -> ReadingRecord:
    """Look up one reading on a :class:`~fusionledger.journal.Journal` or
    :class:`~fusionledger.revision.Revision`, returning its adoption conclusion
    and contemporaneous bias estimate."""
    return source.reading(key)

