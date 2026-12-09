"""Multi-candidate positioning reports for reflective areas.

A reflective-area report carries several candidate positions together with
their *initial credibility*: the relative chance, before combining the
candidate positions with the ledger history, that each candidate identity is
the single genuine measurement.

Generative model (exactly one real candidate):

* candidate ``i`` is the genuine ordinary positioning reading.  Its value is
  evaluated with the same scalar Gaussian observation caliber as every other
  ledger reading: the shared ledger prediction at the report time, the
  registered sensor projection/noise, the standardized innovation and the
  ordinary squared gate threshold;
* every other candidate is an independent reflection draw uniformly spread
  over the report's reflection interval ``[low, high]``, independent of the
  device state and of the real reading.

For hypothesis ``Z = i`` the report evidence is therefore

.. math::

    A_i = c_i \, g_i \prod_{j \\ne i} u_j,

where ``c_i`` is the normalized initial credibility, ``g_i`` is the
ordinary Gaussian measurement likelihood of candidate ``i`` against the
shared prediction and ``u_j = 1/(high-low)`` when candidate ``j`` lies in
the reflection interval and ``0`` otherwise.

The factorized form makes batch processing exact: a batch only needs the
per-candidate factors ``(g_i, u_i, gate result)`` for its own candidates;
the aggregator multiplies the commuting factors in canonical candidate
order, so changing the batch partition or the order in which batch returns
arrive gives bit-identical results to centralized processing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from math import erf, fsum, isfinite, log, sqrt
from typing import Any, Iterable, Mapping, Sequence

from .assimilate import assimilate
from .correction import correct
from .event import Measurement
from .gate import gate_threshold
from .interval import PositionBand
from .predict import predict
from .revision import Revision
from .sensor import Sensor
from .state import State
from .timebase import tick

__all__ = [
    "Candidate",
    "ReflectionRange",
    "ReflectionReport",
    "CandidateReport",
    "ReflectiveReport",
    "PositioningReport",
    "LocationReport",
    "Report",
    "ReportBatch",
    "CandidateVerdict",
    "CandidateEvaluation",
    "CandidateResult",
    "BatchInference",
    "BatchReport",
    "BatchResult",
    "ReportJudgment",
    "ReflectionJudgment",
    "ReportResult",
    "ReportVerdict",
    "ReflectionResult",
    "ReportRecord",
    "PositionDistribution",
    "PositionMixture",
    "ReportStatus",
    "normal_pdf",
    "normal_log_pdf",
    "normal_cdf",
    "gaussian_interval_probability",
    "interval_probability",
    "position_interval_probability",
    "future_interval_probability",
    "state_at",
    "build_candidate_verdict",
    "verdict_from_frame",
    "evaluate_report",
    "infer_report",
    "run_batches",
    "split_report",
    "partition_report",
    "make_batches",
    "infer_batch",
    "evaluate_batch",
    "process_batch",
    "batch_infer",
    "aggregate_batches",
    "merge_batches",
    "combine_batches",
    "aggregate_batch_reports",
    "coerce_candidate",
    "coerce_range",
    "coerce_report",
    "analyze_report",
    "assess_report",
    "process_report",
    "fuse_report",
    "resolve_report",
]

_LOG_TWO_PI = log(2.0 * math.pi)
_NEG_INF = float("-inf")


class ReportStatus:
    """Whole-report conclusions."""

    ACCEPTED = "accepted"
    REJECTED = "rejected"


# ---------------------------------------------------------------------------
# Small value objects
# ---------------------------------------------------------------------------


class Candidate:
    """One candidate identity in a reflection report.

    Construction is tolerant of the common calling conventions::

        Candidate("a", 1.2, 0.7)   # id, position, initial credibility
        Candidate("a", 1.2)        # credibility defaults to 1
        Candidate(1.2, 0.7)        # position, credibility; id assigned later
        Candidate(id="a", position=1.2, credibility=0.7)
        Candidate({"id": "a", "position": 1.2, "weight": 0.7})
    """

    __slots__ = ("_id", "_position", "_credibility")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raw_id = kwargs.pop("id", None)
        if raw_id is None:
            raw_id = kwargs.pop("cid", None)
        if raw_id is None:
            raw_id = kwargs.pop("candidate_id", None)
        if raw_id is None:
            raw_id = kwargs.pop("name", None)
        if raw_id is None:
            raw_id = kwargs.pop("identity", None)

        position = kwargs.pop("position", None)
        if position is None:
            position = kwargs.pop("x", None)
        if position is None:
            position = kwargs.pop("pos", None)
        if position is None:
            position = kwargs.pop("location", None)
        if position is None:
            position = kwargs.pop("value", None)

        credibility = kwargs.pop("credibility", None)
        if credibility is None:
            credibility = kwargs.pop("initial_credibility", None)
        if credibility is None:
            credibility = kwargs.pop("weight", None)
        if credibility is None:
            credibility = kwargs.pop("prior", None)
        if credibility is None:
            credibility = kwargs.pop("confidence", None)
        if credibility is None:
            credibility = kwargs.pop("trust", None)

        if kwargs:
            raise TypeError(f"unexpected Candidate keyword arguments: {sorted(kwargs)}")

        if len(args) == 1 and isinstance(args[0], Mapping):
            mapped = coerce_candidate(args[0])
            object.__setattr__(self, "_id", mapped.id)
            object.__setattr__(self, "_position", mapped.position)
            object.__setattr__(self, "_credibility", mapped.credibility)
            return
        if len(args) == 1 and isinstance(args[0], Candidate):
            object.__setattr__(self, "_id", args[0].id)
            object.__setattr__(self, "_position", args[0].position)
            object.__setattr__(self, "_credibility", args[0].credibility)
            return

        positional_numbers: list[float] = []
        positional_id: Any = raw_id
        for arg in args:
            if isinstance(arg, str) and not isinstance(arg, bytes):
                if positional_id is None:
                    positional_id = arg
            elif isinstance(arg, bool):
                raise ValueError("candidate position/credibility must be finite numbers")
            elif isinstance(arg, (int, float)):
                positional_numbers.append(float(arg))
            else:
                raise TypeError(f"unsupported candidate argument: {type(arg)!r}")

        if position is None:
            if not positional_numbers:
                raise ValueError("candidate requires a position")
            position = positional_numbers[0]
        if credibility is None:
            credibility = positional_numbers[1] if len(positional_numbers) > 1 else 1.0
        elif positional_numbers:
            # Keyword position plus positional numbers is ambiguous; prefer the
            # explicit keyword and treat the numbers as credibility fallback.
            if credibility == 1.0 and len(positional_numbers) >= 2:
                credibility = positional_numbers[1]

        if positional_id is not None and not isinstance(positional_id, str):
            positional_id = str(positional_id)
        self._validate(positional_id, float(position), float(credibility))
        object.__setattr__(self, "_id", positional_id)
        object.__setattr__(self, "_position", float(position))
        object.__setattr__(self, "_credibility", float(credibility))

    @staticmethod
    def _validate(cid: str | None, position: float, credibility: float) -> None:
        if cid is not None and (not isinstance(cid, str) or not cid):
            raise ValueError("candidate identity must be a non-empty string")
        if not isfinite(position):
            raise ValueError("candidate position must be finite")
        if not isfinite(credibility) or credibility < 0:
            raise ValueError("initial credibility must be finite and non-negative")

    @property
    def id(self) -> str | None:
        return self._id

    @property
    def position(self) -> float:
        return self._position

    @property
    def credibility(self) -> float:
        return self._credibility

    def with_id(self, cid: str) -> "Candidate":
        return Candidate(id=cid, position=self._position, credibility=self._credibility)

    def as_dict(self) -> dict[str, Any]:
        return {"id": self._id, "position": self._position, "credibility": self._credibility}

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, Candidate):
            return (self._id, self._position, self._credibility) == (
                other._id,
                other._position,
                other._credibility,
            )
        if isinstance(other, Mapping):
            try:
                return coerce_candidate(other) == self
            except (TypeError, ValueError):
                return False
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self._id, self._position, self._credibility))

    def __repr__(self) -> str:
        return f"Candidate(id={self._id!r}, position={self._position!r}, credibility={self._credibility!r})"


class ReflectionRange:
    """Closed uniform support of reflection candidates: ``[low, high]``."""

    __slots__ = ("_low", "_high")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        low = kwargs.pop("low", None)
        if low is None:
            low = kwargs.pop("lo", None)
        if low is None:
            low = kwargs.pop("lower", None)
        if low is None:
            low = kwargs.pop("min", None)
        high = kwargs.pop("high", None)
        if high is None:
            high = kwargs.pop("hi", None)
        if high is None:
            high = kwargs.pop("upper", None)
        if high is None:
            high = kwargs.pop("max", None)
        if kwargs:
            raise TypeError(f"unexpected ReflectionRange keyword arguments: {sorted(kwargs)}")

        if len(args) == 1 and isinstance(args[0], (Mapping, ReflectionRange)):
            other = args[0]
            if isinstance(other, ReflectionRange):
                low, high = other.low, other.high
            else:
                mapped = coerce_range(other)
                low, high = mapped.low, mapped.high
        elif len(args) == 1 and isinstance(args[0], (Sequence, tuple, list)) and not isinstance(args[0], str):
            pair = tuple(args[0])
            if len(pair) != 2:
                raise ValueError("reflection range must be a (low, high) pair")
            low, high = pair
        elif len(args) == 2:
            low, high = args
        elif args:
            raise TypeError("ReflectionRange expects (low, high)")

        if low is None or high is None:
            raise ValueError("reflection range requires low and high")
        low, high = float(low), float(high)
        if not isfinite(low) or not isfinite(high) or low >= high:
            raise ValueError("reflection range requires finite low < high")
        object.__setattr__(self, "_low", low)
        object.__setattr__(self, "_high", high)

    @property
    def low(self) -> float:
        return self._low

    @property
    def high(self) -> float:
        return self._high

    @property
    def width(self) -> float:
        return self._high - self._low

    def contains(self, position: float) -> bool:
        return self._low <= position <= self._high

    def density(self, position: float) -> float:
        """Uniform density ``1/width`` inside the range, zero outside."""
        return 1.0 / self.width if self.contains(position) else 0.0

    def as_pair(self) -> tuple[float, float]:
        return (self._low, self._high)

    def as_dict(self) -> dict[str, float]:
        return {"low": self._low, "high": self._high}

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, ReflectionRange):
            return (self._low, self._high) == (other._low, other._high)
        if isinstance(other, (tuple, list)) and len(other) == 2:
            return (self._low, self._high) == (float(other[0]), float(other[1]))
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self._low, self._high))

    def __repr__(self) -> str:
        return f"ReflectionRange(low={self._low!r}, high={self._high!r})"


class ReflectionReport:
    """A timestamped report of candidate positions from one reflection event."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        key = kwargs.pop("key", None)
        if key is None:
            key = kwargs.pop("report_key", None)
        if key is None:
            key = kwargs.pop("id", None)
        if key is None:
            key = kwargs.pop("report_id", None)
        time = kwargs.pop("time", None)
        if time is None:
            time = kwargs.pop("timestamp", None)
        if time is None:
            time = kwargs.pop("at", None)
        sensor = kwargs.pop("sensor", None)
        if sensor is None:
            sensor = kwargs.pop("sensor_name", None)
        if sensor is None:
            sensor = kwargs.pop("sensor_id", None)
        candidates = kwargs.pop("candidates", None)
        if candidates is None:
            candidates = kwargs.pop("candidate_list", None)
        if candidates is None:
            candidates = kwargs.pop("items", None)
        if candidates is None:
            candidates = kwargs.pop("positions", None)
        reflection_range = kwargs.pop("reflection_range", None)
        if reflection_range is None:
            reflection_range = kwargs.pop("reflection_band", None)
        if reflection_range is None:
            reflection_range = kwargs.pop("range", None)
        if reflection_range is None:
            reflection_range = kwargs.pop("bounds", None)
        if reflection_range is None:
            reflection_range = kwargs.pop("reflect_range", None)

        # A single mapping may describe the whole report.
        if len(args) == 1 and isinstance(args[0], Mapping) and (
            "candidates" in args[0] or "time" in args[0] or "sensor" in args[0]
        ):
            mapped = args[0]
            key = key if key is not None else mapped.get("key", mapped.get("id"))
            time = time if time is not None else mapped.get("time", mapped.get("timestamp"))
            sensor = sensor if sensor is not None else mapped.get("sensor", mapped.get("sensor_name"))
            candidates = candidates if candidates is not None else mapped.get("candidates", mapped.get("items"))
            reflection_range = (
                reflection_range
                if reflection_range is not None
                else mapped.get("reflection_range", mapped.get("range", mapped.get("bounds")))
            )
            args = ()

        # Type-driven positional parsing.  The canonical positional layout is
        # (key:str, time:int, sensor:str, candidates, reflection_range?),
        # mirroring Measurement(key, time, sensor, value).  Alternative layouts
        # such as (time, sensor, candidates, range) are disambiguated by the
        # relative order of the string and integer arguments.
        string_args: list[tuple[int, str]] = []
        positional_time_index: int | None = None
        for arg_index, arg in enumerate(args):
            if isinstance(arg, ReflectionReport):
                key = key if key is not None else arg.key
                time = time if time is not None else arg.time
                sensor = sensor if sensor is not None else arg.sensor
                candidates = candidates if candidates is not None else arg.candidates
                reflection_range = reflection_range if reflection_range is not None else arg.reflection_range
            elif isinstance(arg, ReflectionRange):
                reflection_range = arg
            elif isinstance(arg, str):
                string_args.append((arg_index, arg))
            elif isinstance(arg, bool):
                raise ValueError("report timestamp must be an integer")
            elif isinstance(arg, int):
                if time is None:
                    time = arg
                    positional_time_index = arg_index
                else:
                    raise ValueError("report received more than one integer timestamp")
            elif self._is_numeric_pair(arg):
                # A tuple pair is always a range; a list pair is a range only
                # once the candidates slot has been seen (canonical order).
                if isinstance(arg, tuple) or candidates is not None:
                    reflection_range = ReflectionRange(float(arg[0]), float(arg[1]))
                else:
                    candidates = arg
            elif isinstance(arg, Mapping):
                if "candidates" in arg or "position" in arg or "x" in arg:
                    candidates = arg if candidates is None else (*_as_tuple(candidates), arg)
                else:
                    raise TypeError(f"unrecognized mapping argument: {arg!r}")
            elif isinstance(arg, (Candidate, tuple, list)):
                candidates = arg if candidates is None else (*_as_tuple(candidates), arg)
            else:
                raise TypeError(f"unsupported report argument: {type(arg)!r}")

        positional_strings = [value for _, value in string_args]
        if len(positional_strings) >= 2:
            if key is None:
                key = positional_strings[0]
            if sensor is None:
                sensor = positional_strings[1]
            if len(positional_strings) > 2 and key is not None and sensor is not None:
                raise ValueError("report received too many string arguments")
        elif len(positional_strings) == 1:
            arg_index, value = string_args[0]
            if key is not None and sensor is None:
                sensor = value
            elif sensor is not None and key is None:
                key = value
            elif positional_time_index is not None:
                # String after the timestamp -> sensor; before it -> key.
                if arg_index > positional_time_index:
                    sensor = sensor if sensor is not None else value
                else:
                    key = key if key is not None else value
            elif time is not None:
                # Timestamp came from a keyword: a lone positional string is
                # most likely the report key.
                key = key if key is not None else value
            else:
                sensor = sensor if sensor is not None else value

        if kwargs:
            raise TypeError(f"unexpected ReflectionReport keyword arguments: {sorted(kwargs)}")

        if time is None:
            raise ValueError("report requires an integer timestamp (milliseconds)")
        tick(time)
        if sensor is None or not isinstance(sensor, str) or not sensor:
            raise ValueError("report requires a registered sensor name")
        if candidates is None:
            raise ValueError("report requires at least one candidate")

        resolved = tuple(coerce_candidate(item, index) for index, item in enumerate(_as_tuple(candidates)))
        if not resolved:
            raise ValueError("report requires at least one candidate")
        ids = [candidate.id for candidate in resolved]
        if any(cid is None for cid in ids):
            resolved = tuple(
                candidate if candidate.id is not None else candidate.with_id(f"c{index}")
                for index, candidate in enumerate(resolved)
            )
        seen_ids: set[str] = set()
        for candidate in resolved:
            if candidate.id in seen_ids:
                raise ValueError(f"duplicate candidate identity {candidate.id!r}")
            seen_ids.add(candidate.id)
        if not any(candidate.credibility > 0 for candidate in resolved):
            raise ValueError("at least one candidate needs positive initial credibility")

        if reflection_range is not None and not isinstance(reflection_range, ReflectionRange):
            reflection_range = coerce_range(reflection_range)

        if key is not None and (not isinstance(key, str) or not key):
            raise ValueError("report key must be a non-empty string when provided")

        object.__setattr__(self, "_key", key)
        object.__setattr__(self, "_time", time)
        object.__setattr__(self, "_sensor", sensor)
        object.__setattr__(self, "_candidates", resolved)
        object.__setattr__(self, "_range", reflection_range)

    @staticmethod
    def _is_numeric_pair(arg: Any) -> bool:
        return (
            isinstance(arg, (tuple, list))
            and len(arg) == 2
            and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in arg)
        )

    @property
    def key(self) -> str | None:
        return self._key

    @property
    def time(self) -> int:
        return self._time

    @property
    def sensor(self) -> str:
        return self._sensor

    @property
    def candidates(self) -> tuple[Candidate, ...]:
        return self._candidates

    @property
    def reflection_range(self) -> ReflectionRange | None:
        return self._range

    # Convenience aliases used by callers with different vocabularies.
    @property
    def id(self) -> str | None:
        return self._key

    @property
    def timestamp(self) -> int:
        return self._time

    @property
    def sensor_name(self) -> str:
        return self._sensor

    @property
    def range(self) -> ReflectionRange | None:
        return self._range

    def candidate(self, identity: str) -> Candidate:
        for candidate in self._candidates:
            if candidate.id == identity:
                return candidate
        raise KeyError(identity)

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self._key,
            "time": self._time,
            "sensor": self._sensor,
            "candidates": [candidate.as_dict() for candidate in self._candidates],
            "reflection_range": None if self._range is None else self._range.as_pair(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ReflectionReport":
        return cls(**dict(data))

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, ReflectionReport):
            return (
                self._key == other._key
                and self._time == other._time
                and self._sensor == other._sensor
                and self._candidates == other._candidates
                and self._range == other._range
            )
        if isinstance(other, Mapping):
            try:
                return coerce_report(other) == self
            except (TypeError, ValueError):
                return False
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self._key, self._time, self._sensor, self._candidates, self._range))

    def __repr__(self) -> str:
        return (
            f"ReflectionReport(key={self._key!r}, time={self._time!r}, sensor={self._sensor!r}, "
            f"candidates={self._candidates!r}, reflection_range={self._range!r})"
        )


# The most likely alternate names for the same report concept.
CandidateReport = ReflectionReport
ReflectiveReport = ReflectionReport
PositioningReport = ReflectionReport
LocationReport = ReflectionReport
Report = ReflectionReport


@dataclass(frozen=True)
class ReportBatch:
    """A slice of a report assigned to one inference batch."""

    batch_id: object
    report: ReflectionReport
    indices: tuple[int, ...] = ()

    @property
    def candidates(self) -> tuple[Candidate, ...]:
        return self.report.candidates


# ---------------------------------------------------------------------------
# Gaussian helpers
# ---------------------------------------------------------------------------


def normal_pdf(x: float, mean: float, variance: float) -> float:
    if variance <= 0 or not isfinite(variance):
        raise ValueError("gaussian variance must be finite and positive")
    return math.exp(normal_log_pdf(x, mean, variance))


def normal_log_pdf(x: float, mean: float, variance: float) -> float:
    if variance <= 0 or not isfinite(variance):
        raise ValueError("gaussian variance must be finite and positive")
    return -0.5 * (_LOG_TWO_PI + log(variance) + (x - mean) ** 2 / variance)


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def gaussian_interval_probability(mean: float, variance: float, low: float, high: float) -> float:
    """Probability that ``N(mean, variance)`` falls in the closed interval."""
    if not all(isfinite(value) for value in (mean, variance, low, high)):
        raise ValueError("interval probability requires finite parameters")
    if variance <= 0:
        raise ValueError("gaussian variance must be positive")
    if low > high:
        raise ValueError("interval low must not exceed high")
    if low == high:
        return 0.0
    std = sqrt(variance)
    probability = normal_cdf((high - mean) / std) - normal_cdf((low - mean) / std)
    return min(1.0, max(0.0, probability))


def interval_probability(state: State, low: float, high: float) -> float:
    """Probability that the state's position marginal lies in ``[low, high]``."""
    return gaussian_interval_probability(state.position, state.covariance.xx, low, high)


def future_interval_probability(
    revision: Revision, motion: Any, time: int, low: float, high: float
) -> float:
    """Propagate a published revision tip to ``time`` and mass a position interval."""
    predicted = predict(revision.latest, time, motion)
    return interval_probability(predicted, low, high)


@dataclass(frozen=True)
class PositionDistribution:
    """Gaussian belief over one axis position."""

    mean: float
    variance: float

    def __post_init__(self) -> None:
        if not isfinite(self.mean) or not isfinite(self.variance) or self.variance <= 0:
            raise ValueError("position distribution requires finite mean and positive variance")

    @property
    def std(self) -> float:
        return sqrt(self.variance)

    def cdf(self, position: float) -> float:
        return normal_cdf((position - self.mean) / self.std)

    def probability(self, low: float, high: float) -> float:
        return gaussian_interval_probability(self.mean, self.variance, low, high)

    def interval(self, sigma: float = 1.96) -> tuple[float, float]:
        radius = self.std * sigma
        return self.mean - radius, self.mean + radius

    def band(self, time: int | None = None, sigma: float = 1.96) -> PositionBand:
        radius = self.std * sigma
        return PositionBand(time if time is not None else 0,
                            self.mean - radius, self.mean, self.mean + radius)

    def as_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "variance": self.variance, "std": self.std}


@dataclass(frozen=True)
class PositionMixture:
    """Weighted mixture of candidate-corresponding position distributions."""

    components: tuple[PositionDistribution, ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.components) != len(self.weights) or not self.components:
            raise ValueError("mixture requires matching non-empty components and weights")
        total = fsum(self.weights)
        if total <= 0 or not all(isfinite(w) and w >= 0 for w in self.weights):
            raise ValueError("mixture weights must be finite non-negative with positive total")

    def probability(self, low: float, high: float) -> float:
        return fsum(
            weight * component.probability(low, high)
            for weight, component in zip(self.weights, self.components)
        )

    @property
    def mean(self) -> float:
        total = fsum(self.weights)
        return fsum(w * c.mean for w, c in zip(self.weights, self.components)) / total


# ---------------------------------------------------------------------------
# Per-candidate inference
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateVerdict:
    """Ordinary gate result plus Bayesian factors for one candidate."""

    index: int
    candidate: Candidate
    report_time: int
    sensor_name: str
    predicted: State
    frame: Any
    residual: float
    innovation_variance: float
    energy: float
    accepted: bool
    threshold: float
    prior: float
    likelihood: float
    log_likelihood: float
    reflection_density: float
    in_range: bool
    updated: State
    weight: float = 0.0
    probability: float = 0.0
    adopted_probability: float = 0.0

    @property
    def id(self) -> str:
        return self.candidate.id or f"c{self.index}"

    @property
    def position(self) -> float:
        return self.candidate.position

    @property
    def credibility(self) -> float:
        return self.candidate.credibility

    @property
    def posterior(self) -> State:
        return self.frame.posterior

    @property
    def info(self) -> Any:
        return self.frame.info

    @property
    def adopted(self) -> bool:
        return self.accepted

    @property
    def gate_passed(self) -> bool:
        return self.accepted

    @property
    def decision(self) -> str:
        return ReportStatus.ACCEPTED if self.accepted else ReportStatus.REJECTED

    @property
    def position_distribution(self) -> PositionDistribution:
        """Position marginal of the ordinary (gate-respecting) posterior."""
        state = self.frame.posterior
        return PositionDistribution(state.position, state.covariance.xx)

    @property
    def hypothetical_distribution(self) -> PositionDistribution:
        """Position marginal after applying this candidate without the gate."""
        return PositionDistribution(self.updated.position, self.updated.covariance.xx)

    @property
    def posterior_probability(self) -> float:
        return self.probability

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "id": self.id,
            "position": self.position,
            "credibility": self.credibility,
            "prior": self.prior,
            "residual": self.residual,
            "innovation_variance": self.innovation_variance,
            "energy": self.energy,
            "accepted": self.accepted,
            "decision": self.decision,
            "threshold": self.threshold,
            "likelihood": self.likelihood,
            "log_likelihood": self.log_likelihood,
            "reflection_density": self.reflection_density,
            "in_range": self.in_range,
            "weight": self.weight,
            "probability": self.probability,
            "adopted_probability": self.adopted_probability,
            "position_mean": self.position_distribution.mean,
            "position_variance": self.position_distribution.variance,
        }


def _candidate_measurement(report: ReflectionReport, candidate: Candidate, index: int) -> Measurement:
    cid = candidate.id or f"c{index}"
    key = f"{report.key or 'report'}#{cid}"
    return Measurement(key=key, time=report.time, sensor=report.sensor, value=candidate.position)


def build_candidate_verdict(
    candidate: Candidate,
    index: int,
    report: ReflectionReport,
    prediction: State,
    sensor: Sensor,
    motion: Any,
    threshold: float,
) -> CandidateVerdict:
    """Run the ordinary observation/gate pipeline for one candidate."""
    threshold = gate_threshold(threshold)
    event = _candidate_measurement(report, candidate, index)
    frame = assimilate(prediction, event, sensor, motion, threshold)
    info = frame.info
    log_g = normal_log_pdf(candidate.position, prediction.position, info.variance)
    try:
        likelihood = math.exp(log_g)
    except OverflowError:
        likelihood = 0.0
    range_ = report.reflection_range
    if range_ is None:
        density, in_range = 1.0, True
    else:
        in_range = range_.contains(candidate.position)
        density = range_.density(candidate.position) if in_range else 0.0
    updated = frame.posterior if frame.accepted else correct(prediction, sensor, info)
    return CandidateVerdict(
        index=index,
        candidate=candidate,
        report_time=report.time,
        sensor_name=report.sensor,
        predicted=prediction,
        frame=frame,
        residual=info.residual,
        innovation_variance=info.variance,
        energy=info.energy(),
        accepted=frame.accepted,
        threshold=threshold,
        prior=candidate.credibility,
        likelihood=likelihood,
        log_likelihood=log_g if isfinite(log_g) else _NEG_INF,
        reflection_density=density,
        in_range=in_range,
        updated=updated,
    )


def verdict_from_frame(
    candidate: Candidate,
    index: int,
    report: ReflectionReport,
    frame: Any,
    threshold: float,
    sensor: Sensor | None = None,
) -> CandidateVerdict:
    """Wrap an existing ordinary :class:`Frame` (e.g. a Journal replay frame)."""
    threshold = gate_threshold(threshold)
    info = frame.info
    log_g = normal_log_pdf(candidate.position, frame.predicted.position, info.variance)
    try:
        likelihood = math.exp(log_g)
    except OverflowError:
        likelihood = 0.0
    range_ = report.reflection_range
    if range_ is None:
        density, in_range = 1.0, True
    else:
        in_range = range_.contains(candidate.position)
        density = range_.density(candidate.position) if in_range else 0.0
    if frame.accepted or sensor is None:
        # The ordinary frame already applied (or withheld) the correction.
        updated = frame.posterior
    else:
        updated = correct(frame.predicted, sensor, info)
    return CandidateVerdict(
        index=index,
        candidate=candidate,
        report_time=report.time,
        sensor_name=report.sensor,
        predicted=frame.predicted,
        frame=frame,
        residual=info.residual,
        innovation_variance=info.variance,
        energy=info.energy(),
        accepted=frame.accepted,
        threshold=threshold,
        prior=candidate.credibility,
        likelihood=likelihood,
        log_likelihood=log_g if isfinite(log_g) else _NEG_INF,
        reflection_density=density,
        in_range=in_range,
        updated=updated,
    )


# ---------------------------------------------------------------------------
# Aggregation / whole-report judgment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BatchInference:
    """The inference return of one candidate batch."""

    batch_id: object
    report: ReflectionReport
    prediction: State
    sensor: Sensor
    threshold: float
    verdicts: tuple[CandidateVerdict, ...]
    uniform_factor: float
    uniform_log_factor: float

    def verdict(self, identity: str) -> CandidateVerdict:
        for verdict in self.verdicts:
            if verdict.id == identity:
                return verdict
        raise KeyError(identity)


@dataclass(frozen=True)
class ReportJudgment:
    """Complete, order-independent judgment for one report."""

    report: ReflectionReport
    status: str
    accepted: bool
    verdicts: tuple[CandidateVerdict, ...]
    weights: tuple[float, ...]
    adopted_ids: tuple[str, ...]
    adopted_weights: tuple[float, ...]
    prediction: State
    threshold: float
    revision_number: int | None = None

    @property
    def rejected(self) -> bool:
        return not self.accepted

    @property
    def is_rejected(self) -> bool:
        return not self.accepted

    @property
    def decision(self) -> str:
        return self.status

    @property
    def outcome(self) -> str:
        return self.status

    @property
    def probabilities(self) -> tuple[float, ...]:
        return self.weights

    @property
    def adopted_probabilities(self) -> tuple[float, ...]:
        return self.adopted_weights

    def verdict(self, identity: str | int) -> CandidateVerdict:
        if isinstance(identity, int) and not isinstance(identity, bool):
            return self.verdicts[identity]
        for verdict in self.verdicts:
            if verdict.id == identity:
                return verdict
        raise KeyError(identity)

    def get(self, identity: str, default: Any = None) -> CandidateVerdict | Any:
        try:
            return self.verdict(identity)
        except KeyError:
            return default

    def __getitem__(self, identity: str | int) -> CandidateVerdict:
        return self.verdict(identity)

    def __contains__(self, identity: object) -> bool:
        return any(verdict.id == identity for verdict in self.verdicts)

    def identity_distribution(self) -> dict[str, float]:
        """Posterior probability that each candidate is the real reading."""
        return {verdict.id: weight for verdict, weight in zip(self.verdicts, self.weights)}

    # Convenience aliases matching the query vocabulary of the specification.
    distribution = identity_distribution
    candidate_probabilities = identity_distribution
    real_candidate_distribution = identity_distribution

    def real_reading_distribution(self) -> dict[str, float]:
        """Distribution of the real reading conditioned on gate-adopted candidates."""
        return {
            verdict.id: adopted
            for verdict, adopted in zip(self.verdicts, self.adopted_weights)
            if verdict.accepted
        }

    adopted_distribution = real_reading_distribution
    adopted_probability_map = real_reading_distribution

    def adoption(self, identity: str) -> bool:
        return self.verdict(identity).accepted

    def position_distribution(self, identity: str) -> PositionDistribution:
        return self.verdict(identity).position_distribution

    def position_distributions(self) -> dict[str, PositionDistribution]:
        return {verdict.id: verdict.position_distribution for verdict in self.verdicts}

    def adopted_position_distributions(self) -> dict[str, PositionDistribution]:
        return {
            verdict.id: verdict.position_distribution
            for verdict in self.verdicts
            if verdict.accepted
        }

    def position_bands(self, sigma: float = 1.96) -> dict[str, PositionBand]:
        return {
            verdict.id: verdict.position_distribution.band(self.report.time, sigma)
            for verdict in self.verdicts
        }

    def position_mixture(self, *, adopted_only: bool = True) -> PositionMixture:
        if adopted_only:
            components = tuple(
                verdict.position_distribution
                for verdict in self.verdicts
                if verdict.accepted
            )
            weights = tuple(
                adopted for verdict, adopted in zip(self.verdicts, self.adopted_weights)
                if verdict.accepted
            )
        else:
            components = tuple(verdict.position_distribution for verdict in self.verdicts)
            weights = self.weights
        if not components:
            raise ValueError("report was rejected: no adopted candidate position distribution")
        return PositionMixture(components, weights)

    def interval_probability(self, low: float, high: float) -> float:
        """Mass of the shared ledger prediction at the report time."""
        return interval_probability(self.prediction, low, high)

    def future_interval_probability(
        self, future_time: int, low: float, high: float, motion: Any
    ) -> float:
        """Propagate the report-time prediction to ``future_time`` and mass an interval."""
        predicted = predict(self.prediction, future_time, motion)
        return interval_probability(predicted, low, high)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.report.key,
            "time": self.report.time,
            "sensor": self.report.sensor,
            "status": self.status,
            "accepted": self.accepted,
            "decision": self.decision,
            "threshold": self.threshold,
            "revision_number": self.revision_number,
            "reflection_range": None
            if self.report.reflection_range is None
            else list(self.report.reflection_range.as_pair()),
            "probabilities": list(self.weights),
            "adopted_ids": list(self.adopted_ids),
            "adopted_probabilities": list(self.adopted_weights),
            "real_reading_distribution": self.real_reading_distribution(),
            "identity_distribution": self.identity_distribution(),
            "position_distributions": {
                cid: dist.as_dict() for cid, dist in self.position_distributions().items()
            },
            "candidates": [verdict.as_dict() for verdict in self.verdicts],
            "prediction": {
                "time": self.prediction.time,
                "position": self.prediction.position,
                "velocity": self.prediction.velocity,
                "covariance": self.prediction.covariance.matrix(),
            },
        }


ReflectionJudgment = ReportJudgment
ReportResult = ReportJudgment
ReportVerdict = ReportJudgment
ReflectionResult = ReportJudgment
CandidateEvaluation = CandidateVerdict
CandidateResult = CandidateVerdict
BatchReport = BatchInference
BatchResult = BatchInference


@dataclass(frozen=True)
class ReportRecord:
    """Immutable ledger retention of a report receipt judgment."""

    key: str
    sequence: int
    report: ReflectionReport
    judgment: ReportJudgment
    revision_number: int
    measurement_key: str | None = None


# ---------------------------------------------------------------------------
# Coercion helpers
# ---------------------------------------------------------------------------


def _as_tuple(value: Any) -> tuple[Any, ...]:
    if isinstance(value, (tuple, list)):
        return tuple(value)
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, Mapping)):
        return tuple(value)
    return (value,)


def coerce_candidate(value: Any, index: int | None = None) -> Candidate:
    if isinstance(value, Candidate):
        if value.id is None and index is not None:
            return value.with_id(f"c{index}")
        return value
    if isinstance(value, bool):
        raise ValueError("candidate position must be a finite number")
    if isinstance(value, (int, float)):
        candidate = Candidate(position=float(value))
        return candidate.with_id(f"c{index}") if index is not None else candidate
    if isinstance(value, Mapping):
        data = dict(value)
        cid = data.get("id", data.get("cid", data.get("candidate_id", data.get("name"))))
        position = data.get("position", data.get("x", data.get("pos", data.get("location", data.get("value")))))
        credibility = data.get(
            "credibility",
            data.get("initial_credibility", data.get("weight", data.get("prior", data.get("confidence", 1.0)))),
        )
        if position is None:
            raise ValueError(f"candidate mapping {data!r} has no position")
        candidate = Candidate(id=cid if isinstance(cid, str) and cid else None,
                              position=position, credibility=credibility)
        if candidate.id is None and index is not None:
            candidate = candidate.with_id(f"c{index}")
        return candidate
    if isinstance(value, (tuple, list)):
        return Candidate(*tuple(value)) if index is None else Candidate(*tuple(value))
    raise TypeError(f"cannot coerce {type(value)!r} into Candidate")


def coerce_range(value: Any) -> ReflectionRange:
    if value is None:
        return None  # type: ignore[return-value]
    if isinstance(value, ReflectionRange):
        return value
    if isinstance(value, Mapping):
        return ReflectionRange(**dict(value))
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return ReflectionRange(float(value[0]), float(value[1]))
    raise TypeError(f"cannot coerce {type(value)!r} into ReflectionRange")


def coerce_report(value: Any) -> ReflectionReport:
    if isinstance(value, ReflectionReport):
        return value
    if isinstance(value, Mapping):
        return ReflectionReport.from_dict(value)
    raise TypeError(f"cannot coerce {type(value)!r} into ReflectionReport")


def state_at(revision: Revision, time: int, motion: Any) -> State:
    """Causal filtered state at ``time`` using every frame up to that time.

    Reports are not themselves revision events, so this is the shared ledger
    history version every batch builds on.  Frames at or before ``time`` are
    replayed by taking their published posterior; the last one is propagated
    to ``time`` with the same constant-velocity process noise as ``predict``.
    """
    tick(time)
    if time < revision.initial.time:
        raise ValueError("report time precedes the initial state")
    state = revision.initial
    for frame in revision.frames:
        if frame.event.time <= time:
            state = frame.posterior
        else:
            break
    return predict(state, time, motion)


# ---------------------------------------------------------------------------
# Combining factors into the global one-hot posterior
# ---------------------------------------------------------------------------


def _combine(
    ordered: Sequence[CandidateVerdict],
    report: ReflectionReport,
    prediction: State,
    threshold: float,
    revision_number: int | None,
) -> ReportJudgment:
    verdicts = tuple(sorted(ordered, key=lambda verdict: verdict.index))
    k = len(verdicts)
    if k == 0:
        raise ValueError("report has no candidates")

    credibility_total = fsum(verdict.credibility for verdict in verdicts)
    if not isfinite(credibility_total) or credibility_total <= 0:
        raise ValueError("initial credibility must have a positive total")
    priors = tuple(verdict.credibility / credibility_total for verdict in verdicts)

    log_prior = tuple(log(p) if p > 0 else _NEG_INF for p in priors)
    log_uniform = tuple(
        log(verdict.reflection_density) if verdict.reflection_density > 0 else _NEG_INF
        for verdict in verdicts
    )

    log_weights: list[float] = []
    for i in range(k):
        cross = 0.0
        feasible = True
        for j in range(k):
            if j == i:
                continue
            if log_uniform[j] == _NEG_INF:
                feasible = False
                break
            cross += log_uniform[j]
        log_g = verdicts[i].log_likelihood
        if not feasible or log_prior[i] == _NEG_INF or log_g == _NEG_INF:
            log_weights.append(_NEG_INF)
        else:
            log_weights.append(log_prior[i] + log_g + cross)

    peak = max(log_weights)
    if peak == _NEG_INF:
        # No identity is compatible with the hard uniform support (for
        # example several candidates lie outside the declared reflection
        # interval) or every Gaussian evidence underflowed.  The uniform
        # factor is a common constant for every *feasible* hypothesis, so
        # fall back to the credibility-times-Gaussian evidence and let the
        # ordinary gate decide the report status.
        log_weights = [
            log_prior[i] + verdicts[i].log_likelihood
            if log_prior[i] != _NEG_INF and verdicts[i].log_likelihood != _NEG_INF
            else _NEG_INF
            for i in range(k)
        ]
        peak = max(log_weights)
    if peak == _NEG_INF:
        raise ValueError(
            "report evidence is numerically incompatible with every candidate identity "
            "(check credibility, positions and the reflection range)"
        )
    scaled = [math.exp(value - peak) for value in log_weights]
    total = fsum(scaled)
    probabilities = tuple(value / total for value in scaled)

    adopted_indices = tuple(i for i, verdict in enumerate(verdicts) if verdict.accepted)
    adopted_ids = tuple(verdicts[i].id for i in adopted_indices)
    adopted_mass = fsum(probabilities[i] for i in adopted_indices)

    adopted_weights = [0.0] * k
    if adopted_indices:
        if adopted_mass > 0.0:
            for i in adopted_indices:
                adopted_weights[i] = probabilities[i] / adopted_mass
        else:
            # Every gate-adopted identity carries zero model mass (e.g. zero
            # prior).  Fall back to the relative initial credibility inside
            # the adopted set, then to a uniform distribution.
            prior_mass = fsum(priors[i] for i in adopted_indices)
            if prior_mass > 0:
                for i in adopted_indices:
                    adopted_weights[i] = priors[i] / prior_mass
            else:
                for i in adopted_indices:
                    adopted_weights[i] = 1.0 / len(adopted_indices)
    adopted_weights_tuple = tuple(adopted_weights)

    finalized = tuple(
        replace(
            verdict,
            prior=priors[i],
            weight=probabilities[i],
            probability=probabilities[i],
            adopted_probability=adopted_weights_tuple[i],
        )
        for i, verdict in enumerate(verdicts)
    )

    accepted = bool(adopted_indices)
    status = ReportStatus.ACCEPTED if accepted else ReportStatus.REJECTED
    # The innovation pipeline predicts to the report time itself; use that
    # state (rather than a possibly earlier caller-supplied tip) as the
    # shared prediction recorded on the judgment.
    report_prediction = ordered[0].frame.predicted
    return ReportJudgment(
        report=report,
        status=status,
        accepted=accepted,
        verdicts=finalized,
        weights=probabilities,
        adopted_ids=adopted_ids,
        adopted_weights=adopted_weights_tuple,
        prediction=report_prediction,
        threshold=gate_threshold(threshold),
        revision_number=revision_number,
    )


# ---------------------------------------------------------------------------
# Centralized and batch entry points
# ---------------------------------------------------------------------------


def evaluate_report(
    report: ReflectionReport,
    prediction: State,
    sensor: Sensor,
    motion: Any,
    threshold: float = 9.0,
    *,
    revision_number: int | None = None,
) -> ReportJudgment:
    """Fuse a whole report against one shared predicted ledger state."""
    report = coerce_report(report)
    threshold = gate_threshold(threshold)
    verdicts = tuple(
        build_candidate_verdict(candidate, index, report, prediction, sensor, motion, threshold)
        for index, candidate in enumerate(report.candidates)
    )
    return _combine(verdicts, report, prediction, threshold, revision_number)


def infer_report(
    report: ReflectionReport,
    revision: Revision,
    sensors: Mapping[str, Sensor] | Iterable[Sensor],
    motion: Any,
    threshold: float = 9.0,
) -> ReportJudgment:
    """Fuse a report against a published ledger revision (same history version)."""
    report = coerce_report(report)
    registry_map = sensors if isinstance(sensors, Mapping) else {
        sensor.name: sensor for sensor in sensors
    }
    sensor = registry_map.get(report.sensor)
    if sensor is None:
        raise ValueError(f"unknown sensor {report.sensor!r}")
    prediction = state_at(revision, report.time, motion)
    return evaluate_report(report, prediction, sensor, motion, threshold,
                             revision_number=revision.number)


def _fragment_report(report: ReflectionReport, members: Sequence[Candidate]) -> ReflectionReport:
    return ReflectionReport(
        key=report.key,
        time=report.time,
        sensor=report.sensor,
        candidates=tuple(members),
        reflection_range=report.reflection_range,
    )


def _resolve_group(group: Any, report: ReflectionReport) -> tuple[tuple[int, Candidate], ...]:
    """Resolve one batch partition group to ``(original_index, candidate)`` pairs."""
    if isinstance(group, ReportBatch):
        return _resolve_group(group.report, report)
    if isinstance(group, ReflectionReport):
        return tuple(
            _find_member(member, report, fallback_index=index)
            for index, member in enumerate(group.candidates)
        )
    if isinstance(group, Candidate):
        return (_find_member(group, report),)
    if isinstance(group, str):
        for index, candidate in enumerate(report.candidates):
            if candidate.id == group:
                return ((index, candidate),)
        raise KeyError(f"unknown candidate identity {group!r}")
    if isinstance(group, bool):
        raise ValueError("batch group index must be an integer")
    if isinstance(group, int):
        if not 0 <= group < len(report.candidates):
            raise IndexError(f"candidate index {group} out of range")
        return ((group, report.candidates[group]),)
    if isinstance(group, Mapping):
        candidate = coerce_candidate(group)
        return (_find_member(candidate, report),)
    if isinstance(group, (tuple, list)):
        if len(group) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in group):
            # A numeric pair is a reflection range, not a candidate group.
            raise ValueError("batch groups must reference candidates, not a range pair")
        members: list[tuple[int, Candidate]] = []
        for item in group:
            members.extend(_resolve_group(item, report))
        return tuple(members)
    raise TypeError(f"unsupported batch group {type(group)!r}")


def _find_member(candidate: Candidate, report: ReflectionReport, *, fallback_index: int = 0) -> tuple[int, Candidate]:
    if candidate.id is not None:
        for index, existing in enumerate(report.candidates):
            if existing.id == candidate.id:
                return index, existing
    for index, existing in enumerate(report.candidates):
        if existing == candidate:
            return index, existing
    # Value-equal candidate (e.g. reconstructed mapping) – match by position.
    for index, existing in enumerate(report.candidates):
        if existing.position == candidate.position:
            return index, existing
    raise KeyError(f"candidate {candidate!r} is not part of the report")


def split_report(report: ReflectionReport, partition: Any = None) -> tuple[ReportBatch, ...]:
    """Split a report into disjoint candidate batches.

    ``partition`` accepts:

    * ``None`` – one batch containing every candidate (centralized path);
    * an integer ``n`` – ``n`` order-preserving, as-even-as-possible batches;
    * a sequence of groups, each group being a candidate id (``str``),
      original index (``int``), :class:`Candidate`, a candidate mapping,
      a sequence of such references, a :class:`ReflectionReport` fragment or
      a :class:`ReportBatch`.  The groups must cover every candidate once.
    """
    report = coerce_report(report)
    k = len(report.candidates)

    if partition is None:
        return (ReportBatch("batch-0", _fragment_report(report, report.candidates),
                            tuple(range(k))),)

    if isinstance(partition, int) and not isinstance(partition, bool):
        count = partition
        if not 1 <= count <= k:
            raise ValueError("batch count must be between 1 and the number of candidates")
        sizes = [k // count + (1 if i < k % count else 0) for i in range(count)]
        batches: list[ReportBatch] = []
        cursor = 0
        for batch_id, size in enumerate(sizes):
            indices = tuple(range(cursor, cursor + size))
            members = tuple(report.candidates[i] for i in indices)
            batches.append(ReportBatch(
                f"batch-{batch_id}", _fragment_report(report, members), indices,
            ))
            cursor += size
        return tuple(batches)

    groups = _as_tuple(partition)
    resolved_groups: list[tuple[tuple[int, Candidate], ...]] = []
    covered: set[int] = set()
    for group in groups:
        members = _resolve_group(group, report)
        indices = tuple(index for index, _ in members)
        if len(set(indices)) != len(indices):
            raise ValueError("a batch group contains a candidate more than once")
        for index in indices:
            if index in covered:
                raise ValueError("candidate assigned to more than one batch")
            covered.add(index)
        resolved_groups.append(members)
    if covered != set(range(k)):
        missing = tuple(i for i in range(k) if i not in covered)
        raise ValueError(f"batch partition does not cover candidates {missing}")

    batches = []
    for batch_id, members in enumerate(resolved_groups):
        members_sorted = tuple(candidate for _, candidate in sorted(members, key=lambda item: item[0]))
        indices = tuple(index for index, _ in sorted(members, key=lambda item: item[0]))
        batches.append(ReportBatch(
            f"batch-{batch_id}",
            _fragment_report(report, members_sorted),
            indices,
        ))
    return tuple(batches)


# Backward/descriptive alias.
partition_report = split_report
make_batches = split_report


def infer_batch(
    batch: ReportBatch | ReflectionReport,
    prediction: State,
    sensor: Sensor,
    motion: Any,
    threshold: float = 9.0,
) -> BatchInference:
    """Run one batch against the shared ledger prediction and return its factors."""
    if isinstance(batch, ReflectionReport):
        batch = ReportBatch("batch-0", batch, tuple(range(len(batch.candidates))))
    if not isinstance(batch, ReportBatch):
        raise TypeError("batch must be a ReportBatch or ReflectionReport")
    threshold = gate_threshold(threshold)
    indices = batch.indices or tuple(range(len(batch.candidates)))
    if len(indices) != len(batch.candidates):
        raise ValueError("batch indices and candidates must align")
    verdicts = tuple(
        build_candidate_verdict(candidate, index, batch.report, prediction, sensor, motion, threshold)
        for index, candidate in zip(indices, batch.candidates)
    )
    factor = 1.0
    log_factor = 0.0
    for verdict in verdicts:
        factor *= verdict.reflection_density
        if verdict.reflection_density > 0:
            log_factor += log(verdict.reflection_density)
        else:
            log_factor = _NEG_INF
    return BatchInference(
        batch_id=batch.batch_id,
        report=batch.report,
        prediction=prediction,
        sensor=sensor,
        threshold=threshold,
        verdicts=verdicts,
        uniform_factor=factor,
        uniform_log_factor=log_factor,
    )


evaluate_batch = infer_batch
process_batch = infer_batch
batch_infer = infer_batch


def aggregate_batches(
    batch_inferences: Iterable[BatchInference],
    *,
    revision_number: int | None = None,
) -> ReportJudgment:
    """Merge batch inference returns into the whole-report judgment.

    Candidate factors are reordered by their original report index before the
    global one-hot combination, so neither batch partition nor return order can
    change the result.
    """
    inferences = tuple(batch_inferences)
    if not inferences:
        raise ValueError("cannot aggregate an empty batch sequence")
    verdicts = tuple(verdict for inference in inferences for verdict in inference.verdicts)
    if not verdicts:
        raise ValueError("batch returns contain no candidates")
    ordered = tuple(sorted(verdicts, key=lambda verdict: verdict.index))
    first = inferences[0]
    full_report = ReflectionReport(
        key=first.report.key,
        time=first.report.time,
        sensor=first.report.sensor,
        candidates=tuple(verdict.candidate for verdict in ordered),
        reflection_range=first.report.reflection_range,
    )
    return _combine(
        ordered,
        full_report,
        first.prediction,
        first.threshold,
        revision_number,
    )


merge_batches = aggregate_batches
combine_batches = aggregate_batches
aggregate_batch_reports = aggregate_batches


def run_batches(
    report: ReflectionReport,
    prediction: State,
    sensor: Sensor,
    motion: Any,
    threshold: float = 9.0,
    partition: Any = None,
    *,
    revision_number: int | None = None,
) -> ReportJudgment:
    """Split, infer every batch and aggregate – the distributed equivalent of
    :func:`evaluate_report`."""
    report = coerce_report(report)
    batches = split_report(report, partition)
    returns = [infer_batch(batch, prediction, sensor, motion, threshold) for batch in batches]
    return aggregate_batches(returns, revision_number=revision_number)


analyze_report = evaluate_report
assess_report = evaluate_report
process_report = evaluate_report
fuse_report = evaluate_report
resolve_report = evaluate_report
position_interval_probability = interval_probability
