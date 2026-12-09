from math import isclose

from fusionledger import (Covariance, Journal, Measurement, Motion, Reset,
                          ResetFrame, Sensor, State, replay_segment)
from fusionledger.diagnostics import gate_counts
from fusionledger.forecast import forecast as predict_bands
from fusionledger.predict import predict as predict_state
from fusionledger.query import adoption_for, resets, state_at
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


def handover():
    """A field-registered velocity reset keeps position continuous."""
    _,motion,journal = setup()
    rev = journal.edit([Measurement('m1',1000,'distance',1.0),
                        Reset('handover',2000,5.0,0.5),
                        Measurement('m2',3000,'distance',7.1)])
    reset = next(frame for frame in rev.frames if isinstance(frame,ResetFrame))
    assert reset.predicted.position == reset.posterior.position
    assert reset.posterior.velocity == 5.0
    assert reset.posterior.covariance.xv == 0.0
    assert isclose(reset.posterior.covariance.vv,0.25)
    assert adoption_for(rev,'m2').accepted
    return {'reset_time': reset.event.time,
            'registered_velocity': reset.posterior.velocity,
            'velocity_variance': reset.posterior.covariance.vv,
            'smoothed': [state.vector() for state in smooth_states(rev)]}


def scheduled():
    """A reset later than the last reading still enters future forecasts."""
    _,motion,journal = setup()
    rev = journal.edit([Measurement('last',1000,'distance',1.0),
                        Reset('planned',5000,4.0,0.25)])
    assert rev.latest.time == 1000 and [r.key for r in resets(rev)] == ['planned']
    before = state_at(rev,motion,4000)
    after = state_at(rev,motion,6000)
    assert isclose(before.velocity,1.0) and isclose(after.velocity,4.0)
    return {'tip': rev.latest.time,
            'scheduled': [frame.event.key for frame in rev.schedule],
            'velocity_before_reset': before.velocity,
            'velocity_after_reset': after.velocity}


def segmented():
    """Two jobs replay continuous windows; the ledger matches one-pass replay."""
    state,motion,journal = setup()
    sensors = {sensor.name: sensor for sensor in (Sensor('distance',1,0,0.25),
                                                   Sensor('rate',0,1,0.1,1))}
    events = [Measurement('m1',1000,'distance',1.0),
              Reset('boundary',2000,5.0,0.5),
              Measurement('m2',3000,'distance',7.1),
              Reset('middle',4000,-2.0,0.75),
              Measurement('m3',5000,'rate',-2.1)]
    first = replay_segment(state,events,sensors,motion,9.0,start=0,end=2000)
    second = replay_segment(first.boundary,events,sensors,motion,9.0,
                            start=2000,end=10000)
    segmented_rev = journal.ingest([first,second])
    centralized = Journal(state,motion,list(sensors.values())).edit(events)
    assert segmented_rev.frames == centralized.frames
    assert smooth_states(segmented_rev) == smooth_states(centralized)
    return {'first_window': [frame.event.key for frame in first.frames],
            'second_window': [frame.event.key for frame in second.frames],
            'frames_match': segmented_rev.frames == centralized.frames}
