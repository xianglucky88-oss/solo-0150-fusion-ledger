from math import isclose

from fusionledger import Bias, Covariance, Journal, Measurement, Motion, Sensor, State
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


def bias():
    """Registered zero-bias priors, per-reading bias records and history."""
    motion = Motion(0.0)
    initial = State(0, 0, 0, Covariance(1, 0, 1))

    # An uncertain registered bias widens the gate innovation (trajectory and
    # bias uncertainty together): a wild reading is admitted as bias evidence.
    uncertain = Journal(initial, motion,
                        [Sensor('track', 1, 0, 0.25, bias=Bias(0.0, 100.0))])
    wild = uncertain.edit([Measurement('wild', 1000, 'track', 10.0)]).frames[0]
    assert wild.accepted
    assert isclose(wild.info.variance, 102.25)
    assert isclose(wild.bias.estimate, 1000 / 102.25, rel_tol=1e-12)
    assert isclose(wild.bias.variance, 100 - 10000 / 102.25, rel_tol=1e-12)

    # A confident zero-bias prior keeps the ordinary gate strict: rejection
    # leaves the trajectory and the recorded bias prior untouched.
    strict = Journal(initial, motion,
                     [Sensor('track', 1, 0, 0.25, bias=Bias(0.0, 0.01))])
    fault = strict.edit([Measurement('fault', 1000, 'track', 10.0)]).frames[0]
    assert not fault.accepted and fault.posterior == fault.predicted
    assert fault.bias.estimate == 0.0 and isclose(fault.bias.variance, 0.01)

    # One biased tracker plus a calibration-free reference.  The later adopted
    # reference corrects the historical trajectory through smoothing, while
    # the revision-1 reading record keeps its original conclusion and bias.
    journal = Journal(initial, motion, [
        Sensor('track', 1, 0, 0.25, bias=Bias(0.0, 4.0)),
        Sensor('reference', 1, 0, 0.01, priority=1),
    ])
    first_revision = journal.edit([Measurement('track-1', 1000, 'track', 2.0)])
    original = first_revision.reading('track-1')
    assert original.accepted
    assert isclose(original.bias.estimate, 1.28, rel_tol=1e-12)
    assert isclose(original.bias.variance, 1.44, rel_tol=1e-12)

    revision = journal.edit([Measurement('ref-1', 2000, 'reference', 0.05)])
    assert revision.reading('track-1').bias == original.bias
    assert first_revision.reading('track-1').bias == original.bias
    smoothed = smooth_states(revision)
    assert isclose(smoothed[0].position, 0.12, abs_tol=1e-12)
    assert smoothed[0].covariance.xx < first_revision.frames[0].posterior.covariance.xx

    return {
        'wild': {'accepted': wild.accepted, 'energy': wild.info.energy(),
                 'bias': wild.bias.as_dict()},
        'fault': {'accepted': fault.accepted, 'bias': fault.bias.as_dict()},
        'readings': [journal.reading(frame.event.key).as_dict() for frame in revision.frames],
        'smoothed_positions': [state.position for state in smoothed],
        'revision_numbers': [item.number for item in journal.revisions],
        'preserved_track_bias': original.bias.as_dict(),
    }
