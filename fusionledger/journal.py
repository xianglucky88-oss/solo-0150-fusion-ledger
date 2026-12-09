from .event import Measurement
from .gate import gate_threshold
from .ledger_edit import replace_events
from .reflection import (
    ReflectionReport,
    ReportRecord,
    _combine,
    aggregate_batches,
    coerce_report,
    evaluate_report,
    split_report,
    state_at,
    verdict_from_frame,
    infer_batch,
    interval_probability,
)
from .predict import predict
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
        # Immutable retention of every report receipt judgment, keyed by the
        # report key (or an auto-generated sequence key).
        self._report_records: list[ReportRecord] = []
        self._reports: dict[str, ReportRecord] = {}

    @property
    def current(self):
        return self._revision

    @property
    def reports(self) -> dict[str, ReportRecord]:
        """Latest retained record per report key."""
        return dict(self._reports)

    @property
    def report_records(self) -> tuple[ReportRecord, ...]:
        """All retained report receipts in arrival order."""
        return tuple(self._report_records)

    def edit(self, updates=(), *, remove=()):
        if isinstance(updates, ReflectionReport):
            return self.accept_report(updates)
        if isinstance(updates, (list, tuple)) and any(
            isinstance(item, ReflectionReport) for item in updates
        ):
            reports = [item for item in updates if isinstance(item, ReflectionReport)]
            if len(reports) == 1 and len(updates) == 1:
                return self.accept_report(reports[0])
            raise ValueError("a reflection report must be submitted as a single report")
        proposed = replace_events(self._events, updates, remove)
        if proposed == self._events:
            return self._revision
        frames = replay(self._initial, proposed.values(), self._sensors, self._motion, self._threshold)
        newest = Revision(self._revision.number + 1, frames, self._initial)
        self._events, self._revision = proposed, newest
        return newest

    # ------------------------------------------------------------------
    # Multi-candidate reflection reports
    # ------------------------------------------------------------------

    def accept_report(self, report, *, partition=None, batches=None):
        """Accept one candidate report as a single joint inference event.

        Multi-candidate reports are never split into ledger measurements.
        A one-candidate report is routed through the ordinary
        :meth:`edit` measurement path so it is accepted exactly as before.

        ``partition``/``batches`` optionally splits the candidates into
        batches; the returned judgment is identical to centralized fusion.
        """
        report = coerce_report(report)
        sensor = self._sensors.get(report.sensor)
        if sensor is None:
            raise ValueError(f"unknown sensor {report.sensor!r}")

        sequence = len(self._report_records) + 1
        record_key = report.key or f"report-{sequence}"

        if len(report.candidates) == 1:
            return self._accept_single_candidate(report, sensor, record_key, sequence)

        prediction = state_at(self._revision, report.time, self._motion)
        groups = partition if partition is not None else batches
        batch_objects = split_report(report, groups)
        returns = [
            infer_batch(batch, prediction, sensor, self._motion, self._threshold)
            for batch in batch_objects
        ]
        judgment = aggregate_batches(returns, revision_number=self._revision.number)

        record = ReportRecord(
            key=record_key,
            sequence=sequence,
            report=report,
            judgment=judgment,
            revision_number=self._revision.number,
        )
        self._report_records.append(record)
        self._reports[record_key] = record
        return judgment

    submit_report = accept_report
    receive_report = accept_report
    record_report = accept_report
    ingest_report = accept_report
    handle_report = accept_report
    accept_reflection_report = accept_report
    submit_candidate_report = accept_report
    add_reflection_report = accept_report
    process_reflection_report = accept_report

    def _accept_single_candidate(self, report, sensor, record_key, sequence):
        candidate = report.candidates[0]
        measurement_key = report.key or candidate.id or record_key
        revision = self.edit([
            Measurement(measurement_key, report.time, report.sensor, candidate.position)
        ])
        frame = next(
            (frame for frame in revision.frames if frame.event.key == measurement_key),
            None,
        )
        if frame is None:  # pragma: no cover - edit always replays/keeps the key
            raise RuntimeError("single-candidate report produced no ledger frame")
        verdict = verdict_from_frame(
            candidate, 0, report, frame, self._threshold, sensor,
        )
        judgment = _combine(
            [verdict], report, frame.predicted, self._threshold, revision.number,
        )
        record = ReportRecord(
            key=record_key,
            sequence=sequence,
            report=report,
            judgment=judgment,
            revision_number=revision.number,
            measurement_key=measurement_key,
        )
        self._report_records.append(record)
        self._reports[record_key] = record
        return judgment

    def report_record(self, key) -> ReportRecord:
        return self._reports[key]

    def report_judgment(self, key, *, revision=None):
        """The judgment for a report key.

        With no ``revision`` this returns the immutable judgment captured at
        receipt.  Passing a published ``revision`` re-runs the inference
        against that history version (equivalent to :meth:`reassess_report`).
        """
        if revision is None:
            return self._reports[key].judgment
        return self.reassess_report(key, revision=revision)

    def report_history(self, key) -> tuple[ReportRecord, ...]:
        return tuple(record for record in self._report_records if record.key == key)

    def infer_report(self, report):
        """Fuse a report against the current revision without retaining it."""
        report = coerce_report(report)
        sensor = self._sensors.get(report.sensor)
        if sensor is None:
            raise ValueError(f"unknown sensor {report.sensor!r}")
        prediction = state_at(self._revision, report.time, self._motion)
        return evaluate_report(
            report, prediction, sensor, self._motion, self._threshold,
            revision_number=self._revision.number,
        )

    analyze_report = infer_report
    evaluate_report = infer_report

    def reassess_report(self, key, *, revision=None):
        """Re-query the report's candidate judgment under a later ledger version.

        The original receipt judgment stays available via
        :meth:`report_judgment`; this recomputes the inference against the
        supplied revision (default: the current published history), so
        readings adopted after the report -- including late rewrites -- can
        support a different judgment.
        """
        record = self._reports[key]
        report = record.report
        revision = revision or self._revision
        sensor = self._sensors.get(report.sensor)
        if sensor is None:
            raise ValueError(f"unknown sensor {report.sensor!r}")

        if len(report.candidates) == 1 and record.measurement_key is not None:
            frame = next(
                (frame for frame in revision.frames
                 if frame.event.key == record.measurement_key),
                None,
            )
            if frame is not None:
                verdict = verdict_from_frame(
                    report.candidates[0], 0, report, frame, self._threshold, sensor,
                )
                return _combine(
                    [verdict], report, frame.predicted, self._threshold, revision.number,
                )

        prediction = state_at(revision, report.time, self._motion)
        return evaluate_report(
            report, prediction, sensor, self._motion, self._threshold,
            revision_number=revision.number,
        )

    supported_judgment = reassess_report
    later_judgment = reassess_report
    reevaluate_report = reassess_report
    rejudge_report = reassess_report

    def future_interval_probability(self, time, low, high, *, revision=None):
        """Probability that the device position at ``time`` lies in ``[low, high]``.

        Starts from the tip of the chosen published revision and propagates
        with the journal's motion model; the revision itself is unchanged.
        """
        target = revision or self._revision
        predicted = predict(target.latest, time, self._motion)
        return interval_probability(predicted, low, high)

    interval_probability_at = future_interval_probability
    query_interval_probability = future_interval_probability
    probability_in_future_interval = future_interval_probability
