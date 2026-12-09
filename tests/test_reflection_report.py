"""Tests for reflective multi-candidate positioning reports.

These tests exercise the public ``fusionledger`` API: joint one-hot Bayesian
fusion of candidate identities with the ordinary Gaussian gate, exact
batch/partition/order invariance, per-candidate adoption views, adopted
distributions and position distributions, the all-rejected verdict, ledger
receipt retention plus later re-assessment, and future interval probabilities.
"""
import math
from math import erf, sqrt

import pytest

from fusionledger import (
    Candidate,
    Covariance,
    Journal,
    Measurement,
    Motion,
    Sensor,
    State,
    ReflectionRange,
    ReflectionReport,
    aggregate_batches,
    evaluate_report,
    infer_batch,
    interval_probability,
    run_batches,
    split_report,
    state_at,
)


def make_journal(threshold=9.0):
    state = State(0, 0, 1, Covariance(1, 0, 1))
    motion = Motion(0.2)
    sensors = [Sensor("distance", 1, 0, 0.25), Sensor("rate", 0, 1, 0.1, 1)]
    return Journal(state, motion, sensors, threshold=threshold), motion, sensors[0]


def make_report(**overrides):
    defaults = dict(
        key="report-1",
        time=0,
        sensor="distance",
        candidates=[
            Candidate("near", 0.2, 2.0),
            Candidate("mid", 2.0, 1.0),
            Candidate("far", 4.5, 0.5),
        ],
        reflection_range=ReflectionRange(-5.0, 5.0),
    )
    defaults.update(overrides)
    return ReflectionReport(**defaults)


def cdf(z):
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def test_candidate_weights_match_independent_oracle():
    journal, motion, sensor = make_journal()
    report = make_report()
    prediction = state_at(journal.current, report.time, motion)
    judgment = evaluate_report(report, prediction, sensor, motion, journal._threshold)

    h = sensor.vector()
    p = prediction.covariance.matrix()
    s = h[0] * (p[0][0] * h[0] + p[0][1] * h[1]) + h[1] * (p[1][0] * h[0] + p[1][1] * h[1]) + sensor.variance
    mu = prediction.position  # H = (1, 0) for the distance sensor
    cred_total = sum(c.credibility for c in report.candidates)
    expected = []
    for i, candidate in enumerate(report.candidates):
        energy = (candidate.position - mu) ** 2 / s
        likelihood = (2 * math.pi * s) ** -0.5 * math.exp(-0.5 * energy)
        weight = candidate.credibility / cred_total * likelihood
        for j, other in enumerate(report.candidates):
            if j != i:
                weight *= report.reflection_range.density(other.position)
        expected.append(weight)
    total = sum(expected)
    expected_prob = [w / total for w in expected]

    assert judgment.status == "accepted"
    assert judgment.accepted is True
    assert [v.id for v in judgment.verdicts] == ["near", "mid", "far"]
    for verdict, expected_p in zip(judgment.verdicts, expected_prob):
        assert verdict.probability == pytest.approx(expected_p, abs=1e-12)
    assert sum(judgment.weights) == pytest.approx(1.0)
    assert judgment.adopted_ids == ("near", "mid")
    assert judgment.verdict("far").accepted is False
    assert judgment.verdict("near").accepted is True
    adopted = judgment.real_reading_distribution()
    assert set(adopted) == {"near", "mid"}
    assert sum(adopted.values()) == pytest.approx(1.0)
    # The adopted distribution is the global posterior renormalized over gates.
    q = judgment.identity_distribution()
    denom = q["near"] + q["mid"]
    assert adopted["near"] == pytest.approx(q["near"] / denom)
    assert adopted["mid"] == pytest.approx(q["mid"] / denom)


def test_candidate_position_distributions_use_ordinary_update():
    journal, motion, sensor = make_journal()
    judgment = journal.accept_report(make_report())
    near = judgment.position_distribution("near")
    assert near.mean == pytest.approx(0.16)
    assert near.variance == pytest.approx(0.2)
    mid = judgment.position_distribution("mid")
    assert mid.mean == pytest.approx(1.6)
    assert mid.variance == pytest.approx(0.2)
    # Rejected candidate keeps the predicted distribution under gate semantics.
    far = judgment.position_distribution("far")
    assert far.mean == 0.0
    assert far.variance == 1.0
    band = near.band(time=0, sigma=1.96)
    assert band.center == pytest.approx(0.16)
    assert band.low < band.center < band.high


def test_all_candidates_rejected_shows_rejected():
    journal, _, _ = make_journal()
    report = ReflectionReport(
        key="all-bad", time=0, sensor="distance",
        candidates=[Candidate("x", 40.0, 1.0), Candidate("y", 48.0, 1.0)],
        reflection_range=(30.0, 60.0),
    )
    judgment = journal.accept_report(report)
    assert judgment.status == "rejected"
    assert judgment.accepted is False
    assert judgment.rejected is True
    assert judgment.real_reading_distribution() == {}
    assert judgment.adopted_ids == ()
    with pytest.raises(ValueError):
        judgment.position_mixture()
    assert journal.report_judgment("all-bad").status == "rejected"


def test_out_of_range_candidate_is_identified_as_real():
    journal, _, _ = make_journal()
    report = ReflectionReport(
        key="range-discrim", time=0, sensor="distance",
        candidates=[
            Candidate("true", -1.5, 1.0),
            Candidate("d1", 3.0, 1.0),
            Candidate("d2", 7.0, 1.0),
        ],
        reflection_range=(0.0, 10.0),
    )
    judgment = journal.accept_report(report)
    assert judgment.identity_distribution()["true"] == pytest.approx(1.0)
    assert judgment.verdict("true").in_range is False
    assert judgment.verdict("d1").in_range is True


@pytest.mark.parametrize(
    "partition",
    [
        None,
        1,
        2,
        3,
        [["near"], ["mid"], ["far"]],
        [["near", "mid"], ["far"]],
        [["far", "mid"], ["near"]],
        [["near", "far"], ["mid"]],
    ],
)
def test_batch_partition_is_identical_to_central(partition):
    journal, motion, sensor = make_journal()
    report = make_report()
    prediction = state_at(journal.current, report.time, motion)
    central = evaluate_report(report, prediction, sensor, motion, 9.0)

    batches = split_report(report, partition)
    returns = [infer_batch(batch, prediction, sensor, motion, 9.0) for batch in batches]
    merged = aggregate_batches(returns)
    assert merged == central
    assert aggregate_batches(list(reversed(returns))) == central
    assert run_batches(report, prediction, sensor, motion, 9.0, partition) == central


def test_journal_batch_accept_matches_central_and_order_independent():
    report = make_report()
    j_central, _, _ = make_journal()
    central = j_central.accept_report(report)

    j_batch, _, _ = make_journal()
    batched = j_batch.accept_report(
        make_report(), partition=[["far"], ["near", "mid"]]
    )
    assert batched == central

    j_shuffled, _, _ = make_journal()
    # Two batch groups whose return order is reversed at aggregation is handled
    # inside accept_report via split ordering; exercising the lower-level path:
    prediction = state_at(j_shuffled.current, report.time, j_shuffled._motion)
    batches = split_report(report, [["near", "mid"], ["far"]])
    returns = [infer_batch(b, prediction, j_shuffled._sensors["distance"],
                           j_shuffled._motion, 9.0) for b in batches]
    merged_reversed = aggregate_batches(
        list(reversed(returns)), revision_number=j_shuffled.current.number
    )
    assert merged_reversed == central


def test_single_candidate_report_uses_ordinary_acceptance():
    journal, _, _ = make_journal()
    before = journal.current.number
    judgment = journal.accept_report(
        ReflectionReport(key="one", time=1000, sensor="distance",
                         candidates=[Candidate("only", 1.0)])
    )
    assert journal.current.number == before + 1
    frame = journal.current.frames[-1]
    assert frame.event.key == "one"
    assert frame.event.value == 1.0
    assert frame.accepted is True
    assert judgment.accepted is True
    assert judgment.weights == (pytest.approx(1.0),)
    # Identical to a plain ordinary measurement on a fresh journal.
    control, _, _ = make_journal()
    control.edit([Measurement("one", 1000, "distance", 1.0)])
    assert journal.current.latest == control.current.latest
    assert journal.report_judgment("one") is judgment
    # Journal.edit accepts a report directly as a compatibility entry point.
    other, _, _ = make_journal()
    routed = other.edit(ReflectionReport("k", 1000, "distance", [Candidate("z", 1.0)]))
    assert routed.status == "accepted"
    assert other.current.frames[-1].event.key == "k"


def test_receipt_judgment_frozen_and_reassessment_uses_later_readings():
    journal, _, _ = make_journal()
    report = ReflectionReport(
        key="evolving", time=2000, sensor="distance",
        candidates=[Candidate("a", 2.0, 1.0), Candidate("b", 4.0, 1.0)],
        reflection_range=(0.0, 10.0),
    )
    first = journal.accept_report(report)
    frozen = tuple(first.weights)
    assert journal.report_record("evolving").revision_number == 0

    # A late-arriving reading at 1500 rewrites the history used at report time.
    journal.edit([Measurement("late", 1500, "distance", 6.0)])
    assert tuple(journal.report_judgment("evolving").weights) == frozen
    reassessed = journal.reassess_report("evolving")
    assert reassessed.revision_number == journal.current.number
    assert tuple(reassessed.weights) != frozen
    assert journal.supported_judgment("evolving").weights == reassessed.weights


def test_future_interval_probability_matches_gaussian_cdf():
    journal, motion, _ = make_journal()
    journal.edit([Measurement("h", 1000, "distance", 1.0)])
    probability = journal.future_interval_probability(5000, -20.0, 20.0)
    predicted = state_at(journal.current, 5000, motion)
    mu, var = predicted.position, predicted.covariance.xx
    expected = cdf((20 - mu) / math.sqrt(var)) - cdf((-20 - mu) / math.sqrt(var))
    assert probability == pytest.approx(expected, abs=1e-14)
    assert journal.future_interval_probability(5000, -40, 40) >= probability
    with pytest.raises(ValueError):
        journal.future_interval_probability(500, -1, 1)
    assert interval_probability(predicted, -20, 20) == pytest.approx(expected)


def test_validation_and_unknown_sensor():
    with pytest.raises(ValueError):
        Candidate(position=float("nan"))
    with pytest.raises(ValueError):
        Candidate("a", 1.0, -1.0)
    with pytest.raises(ValueError):
        ReflectionRange(1.0, 1.0)
    with pytest.raises(ValueError):
        ReflectionReport(time=0, sensor="distance", candidates=[])
    with pytest.raises(ValueError):
        ReflectionReport(time=0, sensor="distance",
                         candidates=[Candidate("a", 1.0, 0.0)])
    with pytest.raises(ValueError):
        ReflectionReport(time=0, sensor="distance",
                         candidates=[Candidate("a", 1.0), Candidate("a", 2.0)])
    journal, _, _ = make_journal()
    with pytest.raises(ValueError):
        journal.accept_report(ReflectionReport(
            key="ghost", time=0, sensor="missing", candidates=[Candidate("a", 1.0)]))


def test_json_safe_report_dict():
    import json
    judgment = make_journal()[0].accept_report(make_report())
    payload = judgment.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    assert "near" in encoded
    assert payload["status"] == "accepted"
