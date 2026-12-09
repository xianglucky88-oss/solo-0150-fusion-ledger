from math import isclose

from fusionledger import Covariance, Journal, Measurement, Motion, Sensor, State
from fusionledger.diagnostics import gate_counts
from fusionledger.forecast import forecast as predict_bands
from fusionledger.predict import predict as predict_state
from fusionledger.reconciliation import compare_revisions
from fusionledger.score import score as accuracy
from fusionledger.series import smoothed_bands
from fusionledger.smoother import smooth as smooth_states


def setup():
    motion = Motion(0.2)
    state = State(0,0,1,Covariance(1,0,1))
    sensors = (Sensor('distance',1,0,0.25),Sensor('rate',0,1,0.1,1))
    return state,motion,Journal(state,motion,sensors)


def predict():
    state,motion,_ = setup()
    advanced = predict_state(state,2000,motion)
    assert advanced.vector() == (2,1) and isclose(advanced.covariance.xx,5+0.2*8/3)
    return {'mean': advanced.vector(), 'covariance': advanced.covariance.matrix()}


def assimilate():
    _,_,journal = setup()
    result = journal.edit([Measurement('a',0,'distance',1)]).frames[0]
    assert result.accepted and isclose(result.posterior.position,0.8)
    assert isclose(result.posterior.covariance.xx,0.2)
    return {'mean': result.posterior.vector(), 'covariance': result.posterior.covariance.matrix()}


def coincident():
    _,_,journal = setup()
    a,b = Measurement('a',1000,'rate',1.2),Measurement('b',1000,'distance',1.5)
    revision = journal.edit([a,b])
    assert tuple(frame.event.key for frame in revision.frames) == ('b','a')
    assert len(smoothed_bands(revision)) == 1 and smooth_states(revision)[0] == revision.latest
    return {'order': [frame.event.key for frame in revision.frames], 'last': revision.latest.vector()}


def gate():
    _,_,journal = setup()
    revision = journal.edit([Measurement('fault',1000,'distance',500)])
    frame = revision.frames[0]
    assert not frame.accepted and frame.posterior == frame.predicted
    return {'counts': gate_counts(revision), 'energy': frame.info.energy()}


def late():
    _,_,journal = setup()
    _,_,control = setup()
    early,late = Measurement('early',1000,'distance',0.4),Measurement('last',3000,'distance',3.1)
    initial = journal.edit([late])
    repaired = journal.edit([early])
    assert repaired.latest != initial.latest and repaired.frames == control.edit([early,late]).frames
    return {'revision': repaired.number, 'changed': compare_revisions(initial,repaired)}


def rollback():
    _,_,journal = setup()
    valid = journal.edit([Measurement('a',1000,'distance',0.9)])
    try:
        journal.edit([Measurement('b',1500,'unknown',1)],remove=['a'])
    except ValueError:
        assert journal.current is valid and journal.edit() is valid
        return {'retained': valid.frames[0].event.key, 'revision': valid.number}
    raise AssertionError('invalid revision installed')


def smooth():
    _,_,journal = setup()
    rev = journal.edit([Measurement('first',1000,'distance',0.9),Measurement('last',3000,'distance',4)])
    series = smooth_states(rev)
    assert series[-1] == rev.latest and series[0].covariance.xx < rev.frames[0].posterior.covariance.xx
    assert series[0].position > rev.frames[0].posterior.position
    return [state.vector() for state in series]


def forecast():
    _,motion,journal = setup()
    rev = journal.edit([Measurement('a',1000,'distance',1)])
    bands = predict_bands(rev,motion,(1000,2000,4000))
    widths = [band.high-band.low for band in bands]
    assert widths == sorted(widths) and journal.current is rev
    return widths


def score():
    _,_,journal = setup()
    rev = journal.edit([Measurement('a',1000,'distance',1),Measurement('b',2000,'distance',2)])
    result = accuracy(smoothed_bands(rev),{1000: 1.0,2000: 2.0,5000: 99.0})
    assert result.matched == 2 and result.coverage == 1 and result.rmse < 1e-12
    return result.__dict__


def reconcile():
    _,_,journal = setup()
    early,late = Measurement('early',1000,'distance',0.9),Measurement('late',2000,'rate',1.1)
    before = journal.edit([early,late])
    after = journal.edit(remove=['early'])
    assert compare_revisions(before,after) == ('early','late')
    assert journal.edit([late]) is after
    return {'changed': compare_revisions(before,after), 'active': after.frames[0].event.key}


def reflection():
    """Reflective-area report: one real candidate plus uniform reflection decoys."""
    from fusionledger.reflection import Candidate, ReflectionReport

    _, motion, journal = setup()
    report = ReflectionReport(
        key='reflect-1', time=0, sensor='distance',
        candidates=(
            Candidate('near', 0.2, 2.0),
            Candidate('mid', 2.0, 1.0),
            Candidate('far', 4.5, 0.5),
        ),
        reflection_range=(-5.0, 5.0),
    )
    central = journal.accept_report(report)
    assert central.status == 'accepted' and central.accepted
    assert [v.id for v in central.verdicts] == ['near', 'mid', 'far']
    assert central.verdict('far').accepted is False
    assert central.verdict('near').accepted and central.verdict('mid').accepted
    assert sum(central.weights) == 1.0
    adopted = central.real_reading_distribution()
    assert set(adopted) == {'near', 'mid'} and abs(sum(adopted.values()) - 1.0) < 1e-12
    assert central.identity_distribution()['near'] > central.identity_distribution()['mid']

    # The same report split into batches (and with reversed return order) must
    # reproduce the centralized judgment exactly.
    _, _, batched_journal = setup()
    partitioned = batched_journal.accept_report(
        ReflectionReport(
            key='reflect-1', time=0, sensor='distance',
            candidates=report.candidates, reflection_range=report.reflection_range,
        ),
        partition=[['near'], ['mid', 'far']],
    )
    assert partitioned == central
    assert batched_journal.report_judgment('reflect-1') is partitioned

    # Every candidate failing the ordinary gate makes the report rejected.
    rejected_journal = setup()[2]
    rejected = rejected_journal.accept_report(ReflectionReport(
        key='reflect-bad', time=0, sensor='distance',
        candidates=[Candidate('x', 40.0, 1.0), Candidate('y', 48.0, 1.0)],
        reflection_range=(30.0, 60.0),
    ))
    assert rejected.status == 'rejected' and not rejected.accepted
    assert rejected.real_reading_distribution() == {}

    # The receipt judgment is frozen; a later adopted late reading supports a
    # freshly recomputed judgment, and future interval mass uses Gaussian CDF.
    ledger = setup()[2]
    target = ReflectionReport(
        key='reflect-later', time=2000, sensor='distance',
        candidates=[Candidate('a', 2.0, 1.0), Candidate('b', 4.0, 1.0)],
        reflection_range=(0.0, 10.0),
    )
    first = ledger.accept_report(target)
    frozen = tuple(first.weights)
    ledger.edit([Measurement('late-1500', 1500, 'distance', 6.0)])
    assert tuple(ledger.report_judgment('reflect-later').weights) == frozen
    supported = ledger.reassess_report('reflect-later')
    assert tuple(supported.weights) != frozen
    probability = ledger.future_interval_probability(5000, -20.0, 20.0)
    assert 0.0 < probability < 1.0

    return {
        'status': central.status,
        'candidate_probabilities': central.identity_distribution(),
        'adopted_distribution': adopted,
        'adoptions': {v.id: v.accepted for v in central.verdicts},
        'position_means': {cid: dist.mean for cid, dist in central.position_distributions().items()},
        'partition_invariant': partitioned == central,
        'rejected_status': rejected.status,
        'later_judgment_weights': supported.identity_distribution(),
        'future_interval_probability': probability,
    }
