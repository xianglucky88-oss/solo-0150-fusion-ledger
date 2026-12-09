"""End-to-end checks for handover velocity resets and segmented replay.

Run from the repository root:  python3 -B -m tests.test_resets
"""
from math import isclose, isfinite

from fusionledger import (Covariance, Frame, Journal, Measurement, Motion,
                          Reset, ResetFrame, SegmentReport, Sensor, State,
                          merge_reports, replay_segment)
from fusionledger.diagnostics import gate_counts
from fusionledger.forecast import forecast, forecast_state
from fusionledger.query import adoption_for, bands_at, resets, state_at
from fusionledger.reconciliation import compare_revisions
from fusionledger.replay import replay
from fusionledger.series import smoothed_bands
from fusionledger.smoother import smooth

run_segment = replay_segment

MOTION = Motion(0.2)
INIT = State(0, 0, 1, Covariance(1, 0, 1))
SENSORS = (Sensor('distance', 1, 0, 0.25),
           Sensor('rate', 0, 1, 0.1, 1))


def journal():
    return Journal(INIT, MOTION, SENSORS)


def check(label, condition):
    if not condition:
        raise AssertionError(label)
    print('ok -', label)


def test_reset_validation():
    for kwargs in (dict(velocity=float('nan'), deviation=1.0),
                   dict(velocity=1.0, deviation=0.0),
                   dict(velocity=1.0, deviation=-1.0),
                   dict(velocity=1.0, deviation=float('inf'))):
        try:
            Reset('r', 1000, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid reset accepted')
    check('reset requires finite velocity and positive standard deviation', True)
    try:
        Reset('', 1000, 1.0, 1.0)
    except ValueError:
        check('empty reset identity rejected', True)
    else:
        raise AssertionError('empty reset key accepted')


def test_position_continuity_and_independence():
    j = journal()
    rev = j.edit([Measurement('m1', 1000, 'distance', 1.0),
                  Reset('h', 2000, 5.0, 0.5),
                  Measurement('m2', 3000, 'distance', 7.1)])
    rf = next(f for f in rev.frames if isinstance(f, ResetFrame))
    check('position stays continuous across reset',
          rf.posterior.position == rf.predicted.position)
    check('position variance unchanged by reset',
          rf.posterior.covariance.xx == rf.predicted.covariance.xx)
    check('velocity replaced by registered value', rf.posterior.velocity == 5.0)
    check('velocity variance is the registered standard deviation squared',
          isclose(rf.posterior.covariance.vv, 0.25))
    check('post-reset velocity independent (zero cross covariance)',
          rf.posterior.covariance.xv == 0.0)


def test_same_time_reading_sees_post_reset_state():
    j = journal()
    rev = j.edit([Reset('h', 2000, 5.0, 0.5),
                  Measurement('r0', 2000, 'rate', 4.9),
                  Measurement('d0', 2000, 'distance', 2.0)])
    kinds = [(type(f).__name__, f.event.key) for f in rev.frames]
    reset_idx = next(i for i, (t, _) in enumerate(kinds) if t == 'ResetFrame')
    check('reset is processed before same-time readings',
          reset_idx == 0 and all(i > reset_idx for i in range(1, len(kinds))))
    # The rate reading updates the post-reset velocity prior, not the pre one.
    rate_frame = next(f for f in rev.frames if f.event.key == 'r0')
    check('same-time rate reading predicts from reset velocity',
          isclose(rate_frame.predicted.velocity, 5.0))
    check('trajectory folds same timestamp to one entry',
          [b.time for b in smoothed_bands(rev)] == [2000])


def test_one_reset_per_timestamp():
    j = journal()
    before = j.edit([Measurement('m', 1000, 'distance', 1.0)])
    try:
        j.edit([Reset('r1', 2000, 5.0, 0.5), Reset('r2', 2000, 6.0, 0.5)])
    except ValueError:
        check('two resets at one instant rejected', True)
    else:
        raise AssertionError('duplicate reset instant accepted')
    check('published revision retained after invalid reset revision',
          j.current is before)


def test_scheduled_reset_forecast_beyond_last_reading():
    j = journal()
    rev = j.edit([Measurement('m', 1000, 'distance', 1.0),
                  Reset('future', 5000, 4.0, 0.25)])
    check('reset after last reading stays scheduled',
          len(rev.frames) == 1 and len(rev.schedule) == 1)
    check('tip stays at last observed instant', rev.latest.time == 1000)
    before = state_at(rev, MOTION, 4000)
    after = state_at(rev, MOTION, 6000)
    check('forecast before scheduled reset uses old trajectory',
          isclose(before.velocity, 1.0, abs_tol=1e-12))
    check('forecast after scheduled reset adopts registered velocity',
          isclose(after.velocity, 4.0, abs_tol=1e-12))
    check('scheduled reset appears in reset listing',
          [r.key for r in resets(rev)] == ['future'])
    # At exactly the reset instant, position is continuous, velocity snapped.
    at = forecast_state(rev, MOTION, 5000)
    prior = forecast_state(rev, MOTION, 4999)
    check('forecast at reset instant snaps velocity', at.velocity == 4.0)
    check('forecast position continuous at reset',
          isclose(at.position, prior.position + prior.velocity * 0.001,
                  abs_tol=1e-9))


def test_later_readings_correct_pre_reset_history():
    j = journal()
    rev = j.edit([Measurement('m1', 1000, 'distance', 1.0),
                  Reset('h', 2000, 5.0, 0.5),
                  Measurement('m2', 3000, 'distance', 9.9)])
    filtered = rev.frames[0].posterior
    smoothed = smooth(rev)[0]
    check('post-reset reading adjusts pre-reset smoothed position',
          smoothed.position != filtered.position)
    check('smoothed covariance stays positive definite',
          all(Covariance(s.covariance.xx, s.covariance.xv, s.covariance.vv)
              for s in smooth(rev)))


def test_segmented_replay_matches_centralized():
    events = [Measurement('m1', 1000, 'distance', 1.0),
              Reset('boundary', 2000, 5.0, 0.5),
              Measurement('m2', 3000, 'distance', 7.1),
              Reset('middle', 4000, -2.0, 0.75),
              Measurement('m3', 5000, 'rate', -2.1)]
    central = replay(INIT, events, {s.name: s for s in SENSORS}, MOTION, 9.0)

    # Cut exactly at a reset instant: the reset belongs to the later segment.
    first = run_segment(INIT, events, {s.name: s for s in SENSORS},
                        MOTION, 9.0, start=0, end=2000)
    second = run_segment(first.boundary, events, {s.name: s for s in SENSORS},
                         MOTION, 9.0, start=2000, end=10_000)
    check('each job reads only its own window',
          [f.event.key for f in first.frames] == ['m1']
          and [f.event.key for f in second.frames] == ['boundary', 'm2', 'middle', 'm3'])
    stitched = first.frames + second.frames
    check('segmented frames equal one-pass replay', stitched == central)

    reports = [SegmentReport(first.boundary, first.frames),
               SegmentReport(second.boundary, second.frames)]
    revision = merge_reports(INIT, reports, MOTION, number=7)
    check('merged revision reproduces centralized frames',
          revision.frames == central and revision.number == 7)

    # A different cut (reset inside a segment) gives the identical trajectory.
    alt_a = run_segment(INIT, events, {s.name: s for s in SENSORS},
                        MOTION, 9.0, start=0, end=3500)
    alt_b = run_segment(alt_a.boundary, events, {s.name: s for s in SENSORS},
                        MOTION, 9.0, start=3500, end=10_000)
    check('reset inside a segment yields the same frames',
          alt_a.frames + alt_b.frames == central)

    # Smoothing, history look-back and forecast agree with a centralized journal.
    j = journal()
    full = j.edit(events)
    check('smoothed trajectories identical under segmentation',
          smooth(revision) == smooth(full))
    check('forecasts identical under segmentation',
          forecast(revision, MOTION, (5000, 6000, 9000))
          == forecast(full, MOTION, (5000, 6000, 9000)))
    for time in (1000, 2000, 3000, 4000, 5000):
        check(f'state_at({time}) identical under segmentation',
              state_at(revision, MOTION, time) == state_at(full, MOTION, time))


def test_segment_continuity_violation_rejected():
    events = [Measurement('m1', 1000, 'distance', 1.0),
              Reset('h', 2000, 5.0, 0.5)]
    first = run_segment(INIT, events, {s.name: s for s in SENSORS},
                        MOTION, 9.0, start=0, end=2000)
    second = run_segment(State(999, 9.0, 9.0, Covariance(2, 0, 2)), events,
                         {s.name: s for s in SENSORS},
                         MOTION, 9.0, start=2000, end=10_000)
    try:
        merge_reports(INIT, [SegmentReport(first.boundary, first.frames),
                             SegmentReport(second.boundary, second.frames)],
                      MOTION)
    except ValueError:
        check('non-continuous segment reports rejected', True)
    else:
        raise AssertionError('discontinuous segments merged')


def test_journal_ingest_matches_edit():
    events = [Measurement('m1', 1000, 'distance', 1.0),
              Reset('h', 2500, 3.0, 0.5),
              Measurement('m2', 4000, 'distance', 6.0)]
    sensors = {s.name: s for s in SENSORS}
    a = run_segment(INIT, events, sensors, MOTION, 9.0, start=0, end=2500)
    b = run_segment(a.boundary, events, sensors, MOTION, 9.0,
                    start=2500, end=10_000)
    segmented = journal()
    seg_rev = segmented.ingest([a, b])
    centralized = journal().edit(events)
    check('ledger ingest equals centralized edit revision',
          seg_rev.frames == centralized.frames
          and seg_rev.schedule == centralized.schedule)


def test_engineer_queries():
    j = journal()
    rev = j.edit([Measurement('good', 1000, 'distance', 1.0),
                  Measurement('bad', 2000, 'distance', 500.0),
                  Reset('h', 3000, 2.0, 0.4),
                  Measurement('later', 4000, 'distance', 3.0)])
    accepted = adoption_for(rev, 'good')
    rejected = adoption_for(rev, 'bad')
    check('adoption lookup reports accepted reading',
          accepted.accepted and accepted.sensor == 'distance')
    check('adoption lookup reports gated reading', not rejected.accepted)
    try:
        adoption_for(rev, 'missing')
    except KeyError:
        check('unknown reading key rejected', True)
    else:
        raise AssertionError('unknown key resolved')
    state = state_at(rev, MOTION, 3000)
    check('time lookup returns position, velocity and uncertainty',
          state.time == 3000 and state.covariance.vv > 0
          and isfinite(state.position) and isfinite(state.velocity))
    reset_frame = next(f for f in rev.frames if isinstance(f, ResetFrame))
    check('registered reset velocity and variance stored on the frame',
          reset_frame.posterior.velocity == 2.0
          and isclose(reset_frame.posterior.covariance.vv, 0.16))
    band = bands_at(rev, MOTION, 4000)
    check('time lookup exposes uncertainty band',
          band.low <= band.center <= band.high and band.time == 4000)
    check('gate counts ignore resets',
          gate_counts(rev) == ((('distance', False), 1), (('distance', True), 2)))


def test_revision_rollback_and_edits():
    j = journal()
    good = j.edit([Reset('h', 2000, 5.0, 0.5),
                   Measurement('m', 1000, 'distance', 1.0)])
    try:
        j.edit([Measurement('x', 1500, 'unknown', 1.0)])
    except ValueError:
        check('invalid mixed revision keeps published version',
              j.current is good)
    else:
        raise AssertionError('unknown sensor installed')
    # Correct and withdraw a reset alongside ordinary readings in one revision.
    corrected = j.edit([Reset('h', 2000, 7.0, 0.25),
                        Measurement('m2', 3000, 'rate', 6.9)])
    check('reset correction installs new revision', corrected.number == 2)
    withdrawn = j.edit(remove=('h',))
    check('reset can be revoked', all(not isinstance(f, ResetFrame)
                                      for f in withdrawn.frames))
    check('compare_revisions lists affected keys',
          set(compare_revisions(corrected, withdrawn)) >= {'h', 'm2'})


def test_no_reset_session_unchanged():
    j = journal()
    rev = j.edit([Measurement('a', 1000, 'distance', 0.9),
                  Measurement('b', 3000, 'distance', 4.0)])
    check('reset-free revision has empty schedule', rev.schedule == ())
    bands = smoothed_bands(rev)
    check('reset-free smoothing still folds unique times',
          [b.time for b in bands] == [1000, 3000])
    check('reset-free forecast still expands',
          forecast(rev, MOTION, (3000, 4000, 6000))[0].high
          < forecast(rev, MOTION, (3000, 4000, 6000))[2].high)


def main():
    for test in (test_reset_validation,
                 test_position_continuity_and_independence,
                 test_same_time_reading_sees_post_reset_state,
                 test_one_reset_per_timestamp,
                 test_scheduled_reset_forecast_beyond_last_reading,
                 test_later_readings_correct_pre_reset_history,
                 test_segmented_replay_matches_centralized,
                 test_segment_continuity_violation_rejected,
                 test_journal_ingest_matches_edit,
                 test_engineer_queries,
                 test_revision_rollback_and_edits,
                 test_no_reset_session_unchanged):
        test()
    print('\nall reset/segmentation checks passed')


if __name__ == '__main__':
    main()
