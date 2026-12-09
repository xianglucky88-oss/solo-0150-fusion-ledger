"""Contract tests for registered fixed zero-bias estimation in Fusion Ledger.

Run from the repository root:

    python3 -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from math import isclose, isfinite

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fusionledger import (  # noqa: E402
    Bias,
    BiasEstimate,
    Covariance,
    Journal,
    Measurement,
    Motion,
    Sensor,
    State,
)
from fusionledger.biasfilter import initial_bias_state  # noqa: E402
from fusionledger.smoother import smooth  # noqa: E402
from fusionledger.series import smoothed_bands  # noqa: E402


def state0():
    return State(0, 0, 0, Covariance(1, 0, 1))


def motion0():
    return Motion(0.0)


def track(prior=None, variance=0.25, name='track', priority=0):
    return Sensor(name, 1, 0, variance, priority, bias=prior)


class LegacyParityTests(unittest.TestCase):
    def test_session_without_bias_is_byte_for_byte_legacy_path(self):
        journal = Journal(
            State(0, 0, 1, Covariance(1, 0, 1)), Motion(0.2),
            [Sensor('distance', 1, 0, 0.25), Sensor('rate', 0, 1, 0.1, 1)])
        revision = journal.edit([Measurement('a', 0, 'distance', 1.0)])
        frame = revision.frames[0]
        self.assertTrue(frame.accepted)
        self.assertTrue(isclose(frame.posterior.position, 0.8))
        self.assertTrue(isclose(frame.posterior.covariance.xx, 0.2))
        self.assertIsNone(frame.bias)
        self.assertIsNone(journal.reading('a').bias)

    def test_plain_sensor_construction_has_no_bias(self):
        sensor = Sensor('d', 1, 0, 0.5)
        self.assertIsNone(sensor.bias)


class BiasRegistrationTests(unittest.TestCase):
    def test_bias_prior_validation(self):
        with self.assertRaises(ValueError):
            Bias(0.0, 0.0)
        with self.assertRaises(ValueError):
            Bias(0.0, -1.0)
        with self.assertRaises(ValueError):
            Bias(float('nan'), 1.0)
        with self.assertRaises(ValueError):
            Bias(0.0, float('inf'))

    def test_uncertainty_keyword_is_standard_deviation(self):
        prior = Bias.from_uncertainty(0.25, 0.5)
        self.assertEqual(prior.estimate, 0.25)
        self.assertTrue(isclose(prior.variance, 0.25))
        self.assertTrue(isclose(prior.uncertainty, 0.5))
        self.assertTrue(isclose(Bias(0.0, uncertainty=2.0).variance, 4.0))

    def test_registration_forms_and_conflicts(self):
        journal = Journal(state0(), motion0(), [track()],
                         biases={'track': (0.1, 0.04)})
        self.assertEqual(journal.biases['track'], Bias(0.1, 0.04))

        journal = Journal(state0(), motion0(), [track()],
                         biases={'track': {'estimate': 0.0, 'uncertainty': 2.0}})
        self.assertTrue(isclose(journal.biases['track'].variance, 4.0))

        with self.assertRaises(ValueError):
            Journal(state0(), motion0(), [track(Bias(0.0, 1.0))],
                    biases={'track': Bias(0.0, 2.0)})

        with self.assertRaises(ValueError):
            Journal(state0(), motion0(), [track()], biases={'ghost': Bias(0, 1)})

    def test_register_bias_after_construction(self):
        journal = Journal(state0(), motion0(), [track()])
        prior = journal.register_bias('track', 0.2, 0.5)
        self.assertEqual(prior, Bias(0.2, 0.5))
        self.assertEqual(journal._sensors['track'].bias, prior)
        with self.assertRaises(ValueError):
            journal.register_bias('ghost', 0.0, 1.0)
        with self.assertRaises(ValueError):
            journal.register_bias('track', estimate=None)

    def test_priors_are_independent_of_each_other_and_initial_trajectory(self):
        specs = {'a': Bias(0.0, 1.0), 'b': Bias(1.0, 4.0)}
        fs = initial_bias_state(state0(), specs)
        self.assertEqual(fs.means, {'a': 0.0, 'b': 1.0})
        self.assertEqual(fs.variances, {'a': 1.0, 'b': 4.0})
        self.assertEqual(fs.cross, {'a': (0.0, 0.0), 'b': (0.0, 0.0)})


class JointUpdateMathTests(unittest.TestCase):
    def test_single_reading_matches_hand_computed_joint_kalman(self):
        # dt=1, Motion(0): Pxx^- = [[2,1],[1,1]]; h=(1,0), R=0.25,
        # b~N(0,100); y=10 -> S = 2 + 100 + 0.25 = 102.25.
        s = 102.25
        journal = Journal(state0(), motion0(), [track(Bias(0.0, 100.0))])
        frame = journal.edit([Measurement('m1', 1000, 'track', 10.0)]).frames[0]
        self.assertTrue(frame.accepted)
        self.assertTrue(isclose(frame.info.variance, s, rel_tol=1e-12))
        self.assertTrue(isclose(frame.info.energy(), 100.0 / s, rel_tol=1e-12))
        self.assertTrue(isclose(frame.posterior.position, 20 / s, rel_tol=1e-12))
        self.assertTrue(isclose(frame.posterior.velocity, 10 / s, rel_tol=1e-12))
        self.assertTrue(isclose(frame.posterior.covariance.xx, 2 - 4 / s, rel_tol=1e-12))
        self.assertTrue(isclose(frame.posterior.covariance.xv, 1 - 2 / s, rel_tol=1e-12))
        self.assertTrue(isclose(frame.posterior.covariance.vv, 1 - 1 / s, rel_tol=1e-12))
        self.assertIsInstance(frame.bias, BiasEstimate)
        self.assertEqual(frame.bias.sensor, 'track')
        self.assertTrue(isclose(frame.bias.estimate, 1000 / s, rel_tol=1e-12))
        self.assertTrue(isclose(frame.bias.variance, 100 - 10000 / s, rel_tol=1e-12))
        self.assertTrue(isclose(frame.bias.uncertainty,
                                (100 - 10000 / s) ** 0.5, rel_tol=1e-12))

    def test_gate_variance_reflects_bias_uncertainty(self):
        # Same wild residual: diffuse prior admits, confident prior rejects.
        diffuse = Journal(state0(), motion0(), [track(Bias(0.0, 100.0))])
        f_diffuse = diffuse.edit([Measurement('w', 1000, 'track', 10.0)]).frames[0]
        self.assertTrue(f_diffuse.accepted)

        confident = Journal(state0(), motion0(), [track(Bias(0.0, 0.01))])
        f_confident = confident.edit([Measurement('w', 1000, 'track', 10.0)]).frames[0]
        self.assertFalse(f_confident.accepted)
        self.assertTrue(isclose(f_confident.info.variance, 2.0 + 0.01 + 0.25))
        self.assertGreater(f_confident.info.energy(), 9.0)

    def test_rejected_reading_is_no_evidence_and_clock_advances(self):
        journal = Journal(state0(), motion0(), [track(Bias(0.0, 0.01))])
        revision = journal.edit([Measurement('bad', 1000, 'track', 10.0)])
        frame = revision.frames[0]
        self.assertFalse(frame.accepted)
        self.assertEqual(frame.posterior, frame.predicted)
        self.assertEqual(frame.bias.estimate, 0.0)
        self.assertTrue(isclose(frame.bias.variance, 0.01))
        # The prediction clock moved to the reading time.
        self.assertEqual(frame.posterior.time, 1000)

        # A later normal reading is identical to a control that never saw the
        # rejected one (propagation semigroup + unchanged bias belief).
        journal.edit([Measurement('ok', 2000, 'track', 0.5)])
        control = Journal(state0(), motion0(), [track(Bias(0.0, 0.01))])
        control.edit([Measurement('ok', 2000, 'track', 0.5)])
        got = journal.current.frames[-1]
        want = control.current.frames[-1]
        self.assertTrue(isclose(got.posterior.position, want.posterior.position, abs_tol=1e-12))
        self.assertTrue(isclose(got.posterior.covariance.xx,
                                want.posterior.covariance.xx, abs_tol=1e-12))
        self.assertTrue(isclose(got.bias.estimate, want.bias.estimate, abs_tol=1e-12))
        self.assertTrue(isclose(got.bias.variance, want.bias.variance, abs_tol=1e-12))

    def test_fixed_bias_converges_with_calibration_free_reference(self):
        # The biased tracker reads a constant offset 0.5 while the calibration
        # free reference anchors the true trajectory at zero; the fixed bias
        # is identified and its uncertainty shrinks over the session.
        journal = Journal(state0(), motion0(), [
            track(Bias(0.0, 100.0), variance=0.01, name='track', priority=0),
            Sensor('ref', 1, 0, 0.001, priority=1),
        ])
        events = []
        for index, t in enumerate(range(1000, 11000, 1000), start=1):
            events.append(Measurement(f't{index}', t, 'track', 0.5))
            events.append(Measurement(f'r{index}', t, 'ref', 0.0))
        revision = journal.edit(events)
        track_frames = [frame for frame in revision.frames
                         if frame.event.sensor == 'track']
        last = track_frames[-1]
        self.assertTrue(all(frame.accepted for frame in track_frames))
        self.assertLess(abs(last.bias.estimate - 0.5), 0.02)
        self.assertLess(last.bias.variance, 0.01)
        self.assertGreater(last.bias.variance, 0.0)

    def test_bias_identifiable_when_initial_trajectory_is_anchored(self):
        # Without a reference, a tight initial trajectory prior breaks the
        # position/bias constant-offset collinearity.
        anchored = State(0, 0, 0, Covariance(1e-6, 0.0, 1.0))
        journal = Journal(anchored, motion0(), [track(Bias(0.0, 100.0), variance=0.01)])
        events = [Measurement(f'm{i}', t, 'track', 0.5)
                  for i, t in enumerate(range(1000, 11000, 1000), start=1)]
        last = journal.edit(events).frames[-1]
        self.assertLess(abs(last.bias.estimate - 0.5), 0.01)
        self.assertLess(last.bias.variance, 0.01)


class ReadingLookupTests(unittest.TestCase):
    def test_journal_and_revision_reading_views(self):
        journal = Journal(state0(), motion0(), [track(Bias(0.3, 0.2))])
        revision = journal.edit([Measurement('k1', 1000, 'track', 1.0)])

        via_journal = journal.reading('k1')
        via_revision = revision.reading('k1')
        via_frame = revision.frame('k1')
        self.assertEqual(via_journal.frame, via_frame)
        self.assertEqual(via_revision.frame, via_frame)
        self.assertTrue(via_journal.accepted)
        self.assertEqual(via_journal.conclusion, 'accepted')
        self.assertIsNotNone(via_journal.bias)
        self.assertEqual(via_journal.bias_estimate, via_frame.bias)
        self.assertEqual(via_journal.sensor, 'track')
        self.assertEqual(via_journal.time, 1000)
        self.assertEqual(via_journal.value, 1.0)

        record_dict = via_journal.as_dict()
        self.assertEqual(record_dict['key'], 'k1')
        self.assertIn('estimate', record_dict['bias'])
        self.assertIn('uncertainty', record_dict['bias'])

        with self.assertRaises(KeyError):
            revision.frame('missing')
        with self.assertRaises(KeyError):
            journal.reading('missing')

    def test_rejected_reading_view_reports_rejection_and_prior_bias(self):
        journal = Journal(state0(), motion0(), [track(Bias(0.0, 0.01))])
        journal.edit([Measurement('bad', 1000, 'track', 500.0)])
        record = journal.reading('bad')
        self.assertFalse(record.accepted)
        self.assertEqual(record.conclusion, 'rejected')
        self.assertFalse(record.adopted)
        self.assertEqual(record.bias.estimate, 0.0)


class HistoryAndReplayTests(unittest.TestCase):
    def test_old_revision_records_remain_queryable_after_later_edit(self):
        journal = Journal(state0(), motion0(), [
            track(Bias(0.0, 4.0)),
            Sensor('reference', 1, 0, 0.01, priority=1),
        ])
        first = journal.edit([Measurement('track-1', 1000, 'track', 2.0)])
        original_record = first.reading('track-1')
        original_bias = original_record.bias

        second = journal.edit([Measurement('ref-1', 2000, 'reference', 0.05)])

        # The published revision objects are immutable snapshots.
        self.assertEqual([r.number for r in journal.revisions], [0, 1, 2])
        self.assertIs(journal.revisions[1], first)
        self.assertEqual(first.reading('track-1').bias, original_bias)
        self.assertEqual(first.frame('track-1').accepted, True)
        # A later-in-time reference does not rewrite the causal early frame.
        self.assertEqual(second.reading('track-1').bias, original_bias)
        self.assertEqual(journal.reading('track-1').bias, original_bias)
        # The reference reading itself has no bias registration.
        self.assertIsNone(second.reading('ref-1').bias)

        # Later adopted reference corrects historical position and uncertainty.
        smoothed = smooth(second)
        self.assertTrue(isclose(smoothed[0].position, 0.12, abs_tol=1e-12))
        self.assertLess(smoothed[0].covariance.xx,
                        first.frames[0].posterior.covariance.xx)
        bands = smoothed_bands(second)
        self.assertEqual([band.time for band in bands], [1000, 2000])

    def test_late_early_insertion_replays_and_old_conclusion_stays(self):
        journal = Journal(state0(), motion0(), [track(Bias(0.0, 1.0))])
        late_only = journal.edit([Measurement('late', 3000, 'track', 3.0)])
        late_frame_before = late_only.frame('late')

        repaired = journal.edit([Measurement('early', 1000, 'track', 0.4)])
        # New revision is a full replay; the old revision still answers as before.
        self.assertEqual(late_only.frame('late'), late_frame_before)
        self.assertIsNot(repaired, late_only)
        keys = [f.event.key for f in repaired.frames]
        self.assertEqual(keys, ['early', 'late'])
        # Replaying the same full set from a fresh journal yields equal frames.
        control = Journal(state0(), motion0(), [track(Bias(0.0, 1.0))])
        control.edit([Measurement('early', 1000, 'track', 0.4),
                      Measurement('late', 3000, 'track', 3.0)])
        self.assertEqual(tuple(repaired.frames), tuple(control.current.frames))

    def test_failed_revision_keeps_bias_aware_version(self):
        journal = Journal(state0(), motion0(), [track(Bias(0.0, 1.0))])
        valid = journal.edit([Measurement('a', 1000, 'track', 0.9)])
        with self.assertRaises(ValueError):
            journal.edit([Measurement('b', 1500, 'unknown', 1)], remove=['a'])
        self.assertIs(journal.current, valid)
        self.assertEqual(journal.edit(), valid)

    def test_event_before_initial_and_unknown_sensor_rejected(self):
        journal = Journal(State(1000, 0.0, 0.0, Covariance(1, 0, 1)),
                         motion0(), [track(Bias(0.0, 1.0))])
        with self.assertRaises(ValueError):
            journal.edit([Measurement('early', 500, 'track', 1.0)])
        with self.assertRaises(ValueError):
            journal.edit([Measurement('x', 1000, 'ghost', 1.0)])
        self.assertEqual(journal.current.number, 0)


class MultipleSensorTests(unittest.TestCase):
    def test_two_independent_biases_and_coincident_order(self):
        journal = Journal(state0(), motion0(), [
            Sensor('a', 1, 0, 0.1), Sensor('b', 1, 0, 0.1)],
            biases={'a': Bias(0.0, 1.0), 'b': Bias(0.0, 1.0)})
        revision = journal.edit([
            Measurement('b1', 1000, 'b', 1.0),
            Measurement('a1', 1000, 'a', 1.0)])
        # Same time/priority: event key order decides (a1 before b1).
        self.assertEqual([f.event.key for f in revision.frames], ['a1', 'b1'])
        for frame in revision.frames:
            self.assertTrue(frame.accepted)
            self.assertIsInstance(frame.bias, BiasEstimate)
            self.assertGreater(frame.bias.variance, 0.0)
            self.assertTrue(isfinite(frame.bias.estimate)
                            and isfinite(frame.bias.variance))

    def test_bias_and_reference_sensors_coexist_in_gate(self):
        journal = Journal(state0(), motion0(), [
            track(Bias(0.0, 0.5), variance=0.25, name='cal'),
            Sensor('ref', 1, 0, 0.01, priority=1)])
        revision = journal.edit([
            Measurement('c', 1000, 'cal', 1.0),
            Measurement('r', 1000, 'ref', 0.0)])
        cal, ref = revision.frames
        self.assertEqual(cal.event.sensor, 'cal')
        self.assertIsNotNone(cal.bias)
        self.assertEqual(ref.event.sensor, 'ref')
        self.assertIsNone(ref.bias)
        # Trajectory covariance stays positive definite after the joint updates.
        cov = revision.latest.covariance
        self.assertGreater(cov.xx, 0)
        self.assertGreater(cov.vv, 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
