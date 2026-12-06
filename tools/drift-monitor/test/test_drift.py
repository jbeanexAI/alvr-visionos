"""Drift monitor tests in simulated time: the real Monitor (pairing, gates, baseline, windows, alerts, corrections)
fed by scenario.py, with a fake Space Calibrator that applies the corrections it accepts.

  uv run --python cpython-3.12-macos-x86_64-none --with openvr==2.12.1401 --with numpy python test_drift.py [-v]

(pyopenvr's macOS library is x86_64-only; drift_monitor imports it.)
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drift_estimator as de  # noqa: E402
import drift_monitor as dm  # noqa: E402
from scenario import Scenario, pose  # noqa: E402

LOG: list[str] = []
dm.log = print if "-v" in sys.argv else LOG.append


class FakeCalibrator:
    """Answers like the Space Calibrator fork (JB-LOCK.md), including its rejection of corrections over 5 cm or
    3 degrees as sent or sooner than min_interval after the last one."""

    def __init__(self, scenario: Scenario, auto_correct: bool = True, min_interval: float = 120.0):
        self.scenario = scenario
        self.auto_correct = auto_correct
        self.min_interval = min_interval
        self.changed_at = 1000.0
        self.lock_events = 0
        self.last = None
        self.corrections: list[dict] = []
        self.rejected: list[str] = []
        self.time = 0.0

    def status(self):
        return {"v": 1, "type": "status", "calibrated": True, "calibration_changed_at": self.changed_at,
                "auto_correct": self.auto_correct, "lock": {"enabled": True, "events": self.lock_events},
                "last_correction": self.last}

    def correct(self, correction_id, rotation, translation, blend_seconds, reason):
        errors = []
        if np.linalg.norm(translation) > 0.05:
            errors.append("translation over 5 cm")
        if math.degrees(2 * math.acos(min(1.0, abs(rotation[0])))) > 3.0:
            errors.append("rotation over 3 degrees")
        if self.last and self.time - self.last["at"] < self.min_interval:
            errors.append("too soon after the last correction")
        if errors:
            self.rejected.append("; ".join(errors))
            return {"v": 1, "type": "correct", "id": correction_id, "accepted": False, "error": "; ".join(errors)}
        self.corrections.append({"id": correction_id, "rotation": rotation, "translation": translation,
                                 "blend_seconds": blend_seconds, "reason": reason, "time": self.time})
        delta = np.eye(4)
        delta[:3, :3] = de.quat_to_matrix(rotation)
        delta[:3, 3] = translation
        self.scenario.correction = delta @ self.scenario.correction
        self.changed_at = self.time
        self.last = {"id": correction_id, "at": self.time}
        return {"v": 1, "type": "correct", "id": correction_id, "accepted": True, "error": None}


class Sim:
    def __init__(self, scenario: Scenario, autocorrect: bool = False, **params):
        self.s = scenario
        self.t = 0.0
        self.params = de.Params(window_seconds=60.0, interval_seconds=60.0)
        for name, value in params.items():
            setattr(self.params, name, value)
        self.spoken: list[str] = []
        self.calibrator = FakeCalibrator(scenario, min_interval=self.params.correction_interval)
        self.dir = Path(tempfile.mkdtemp(prefix="drift-test-"))
        self.monitor = dm.Monitor(self.params, self.dir, self.calibrator, say=self.spoken.append,
                                  autocorrect=autocorrect, clock=lambda: self.s.start + self.t)
        self.monitor.set_steamvr(True, {"left": {"serial": "LHR-L"}, "right": {"serial": "LHR-R"}})
        self.monitor.set_headset("simulated")
        self.next_hand = 0.0
        self.base = scenario.base_stations()
        self.estimates: list[de.Estimate] = []
        self.correction_records: list[dict] = []

    def run(self, seconds: float):
        end = self.t + seconds
        while self.t < end - 1e-9:
            stop = round(self.t + 0.5, 2)
            while self.t < stop - 1e-9:
                if "lighthouse_drift" in self.s.advance(self.t):
                    moved = self.s.base_stations()
                    self.monitor.base_stations_moved(self.s.start + self.t, [
                        {"serial": f"LHB-{i}", "distance_cm": float(np.linalg.norm(b[:3, 3] - a[:3, 3])) * 100,
                         "angle_deg": 0.0} for i, (a, b) in enumerate(zip(self.base, moved))])
                    self.base = moved
                self.monitor.history.append(self.s.start + self.t, self.s.openvr_row(self.t))
                if self.t >= self.next_hand - 1e-9:
                    line, received = self.s.hands_line(self.t)
                    self.monitor.add_hands_line(line, received)
                    self.next_hand += 1 / 30
                self.t = round(self.t + 0.01, 2)
            self.calibrator.time = self.s.start + self.t
            self.monitor.step(self.s.start + self.t)
            if self.monitor.estimates and (not self.estimates or self.monitor.estimates[-1] is not self.estimates[-1]):
                self.estimates.append(self.monitor.estimates[-1])
            record = self.monitor.last_correction
            if record and (not self.correction_records or self.correction_records[-1]["id"] != record["id"]):
                self.correction_records.append(record)

    def learn(self, timeout: float = 120.0):
        self.monitor.request_baseline()
        start = self.t
        while (self.monitor.learning or not self.monitor.baseline) and self.t - start < timeout:
            self.run(1.0)
        assert self.monitor.baseline and not self.monitor.learning, self.monitor.learning_result

    def passed_after(self, t: float) -> list[de.Estimate]:
        """Passing estimates whose whole window comes after scenario time t."""
        return [e for e in self.estimates if e.passed and e.t - self.s.start - self.params.window_seconds >= t]


def assert_matches_truth(test: unittest.TestCase, sim: Sim, estimate: de.Estimate, cm: float = 0.5, deg: float = 0.3):
    vector, yaw = sim.s.true_drift_at(estimate.centroid)
    error_cm = float(np.linalg.norm(vector - estimate.drift_vector_cm))
    error_deg = abs(estimate.yaw_deg - yaw)
    print(f"    estimate {np.round(estimate.drift_vector_cm, 2)} cm yaw {estimate.yaw_deg:+.3f}; truth "
          f"{np.round(vector, 2)} cm yaw {yaw:+.3f}; error {error_cm:.3f} cm {error_deg:.3f} deg; "
          f"residual {estimate.residual_cm:.2f} cm, samples {estimate.samples}")
    test.assertLess(error_cm, cm)
    test.assertLess(error_deg, deg)


class FitTests(unittest.TestCase):
    def test_exact_fit_and_correction_round_trip(self):
        rng = np.random.default_rng(5)
        drift = np.eye(4)
        drift[:3, :3] = de.rotation_y(math.radians(2.0))
        drift[:3, 3] = [0.03, -0.01, 0.02]
        baselines = {0: pose((0.01, -0.03, 0.06), yaw=10, pitch=-30), 1: pose((-0.01, -0.03, 0.06), yaw=-10, pitch=-30)}
        pairs = []
        for i in range(400):
            head = pose((0.5, 1.6, -0.3), yaw=rng.uniform(-40, 40), pitch=-20)
            hand_in_head = pose((rng.uniform(-0.4, 0.4), rng.uniform(-0.6, -0.2), rng.uniform(-0.5, -0.2)),
                                yaw=rng.uniform(-60, 60), pitch=rng.uniform(-40, 40), roll=rng.uniform(-60, 60))
            hand = i % 2
            controller = drift @ head @ hand_in_head @ baselines[hand]
            pairs.append(de.Pair(hand, 100.0 + i * 0.1, head, hand_in_head, controller))
        estimate = de.fit_drift(pairs, baselines, de.Params(), 200.0)
        undo = de.inverse(drift)
        self.assertTrue(estimate.passed, estimate.reasons)
        self.assertAlmostEqual(estimate.yaw_deg, 2.0, places=5)
        np.testing.assert_allclose(estimate.drift_vector_cm,
                                   (estimate.centroid - (undo[:3, :3] @ estimate.centroid + undo[:3, 3])) * 100, atol=1e-5)
        rotation, translation, _, _ = de.correction(estimate, de.Params())
        for pair in pairs[:20]:
            corrected = de.apply_correction(rotation, translation, pair.controller)
            np.testing.assert_allclose(corrected, pair.head @ pair.hand_in_head @ baselines[pair.hand], atol=1e-6)

    def test_correction_stays_within_space_calibrators_caps(self):
        # Space Calibrator rejects a translation over 5 cm as sent, which includes the yaw's lever arm from the
        # universe origin, or a rotation over 3 degrees. The correction is scaled down as a whole to fit.
        for centroid, expected_scale in (((0.0, 1.2, 0.0), 0.5), ((3.0, 1.2, -2.0), None)):
            with self.subTest(centroid=centroid):
                estimate = de.Estimate(t=0, samples=(300, 300), bins=60, reasons=[], fitted=True)
                estimate.correction_yaw = math.radians(-6.0)
                estimate.centroid = np.array(centroid)
                estimate.correction_translation = estimate.centroid + np.array([0.0, 0.0, 0.09]) - \
                    de.rotation_y(estimate.correction_yaw) @ estimate.centroid
                rotation, translation, shift_cm, yaw_deg = de.correction(estimate, de.Params())
                angle = math.degrees(2 * math.acos(min(1.0, rotation[0])))
                print(f"    centroid {centroid}: yaw {yaw_deg:+.3f} deg, shift {shift_cm:.3f} cm, "
                      f"translation sent {np.linalg.norm(translation) * 100:.3f} cm")
                self.assertLessEqual(angle, 3.0)
                self.assertLessEqual(np.linalg.norm(translation), 0.05)
                self.assertAlmostEqual(yaw_deg / -6.0, shift_cm / 9.0, places=6)
                if expected_scale:
                    self.assertAlmostEqual(yaw_deg / -6.0, expected_scale, places=4)
                moved = de.quat_to_matrix(rotation) @ estimate.centroid + translation
                np.testing.assert_allclose(moved - estimate.centroid, [0, 0, shift_cm / 100], atol=1e-5)


class MonitorTests(unittest.TestCase):
    def test_recovers_planted_drift(self):
        sim = Sim(Scenario(seed=3))
        sim.learn()
        planted = sim.t + 1
        sim.s.plant_drift(planted, 1.2, (-0.6, 0.4, 2.2))
        sim.run(200)
        passed = sim.passed_after(planted)
        self.assertGreaterEqual(len(passed), 2)
        for estimate in passed:
            assert_matches_truth(self, sim, estimate)
        self.assertTrue(any("Controller drift" in text for text in sim.spoken))
        self.assertEqual(sim.calibrator.corrections, [])

    def test_no_drift_reads_zero(self):
        sim = Sim(Scenario(seed=4))
        sim.learn()
        sim.run(200)
        passed = [e for e in sim.estimates if e.passed]
        self.assertGreaterEqual(len(passed), 3)
        for estimate in passed:
            print(f"    drift {estimate.drift_cm:.3f} cm, yaw {estimate.yaw_deg:+.3f} deg")
            self.assertLess(estimate.drift_cm, 0.5)
            self.assertLess(abs(estimate.yaw_deg), 0.3)
        self.assertEqual(sim.spoken, [])

    def test_clock_offset_is_measured(self):
        sim = Sim(Scenario(seed=5, clock_offset=14.8))
        sim.learn()
        planted = sim.t + 1
        sim.s.plant_drift(planted, -0.8, (1.5, 0.0, -1.0))
        sim.run(200)
        self.assertAlmostEqual(sim.monitor.headset_clock.offset, 0.004 - 14.8, places=6)
        passed = sim.passed_after(planted)
        self.assertGreaterEqual(len(passed), 2)
        for estimate in passed:
            assert_matches_truth(self, sim, estimate)

    def test_grip_shift_on_one_hand_is_rejected(self):
        # A slip straight forward with both hands nearly still looks like a yaw to the positions; only the
        # orientation and per-hand checks see it, and a window can get through. Two agreeing windows are needed
        # before a correction, so none is ever sent.
        cases = (((0.0, 0.0, -2.0), 4.0, 0), ((1.5, 1.0, 0.0), 0.0, 0), ((0.0, 0.0, -2.0), 0.0, 1))
        for translation_cm, yaw, allowed in cases:
            for seed in (6, 16, 26):
                with self.subTest(translation_cm=translation_cm, yaw=yaw, seed=seed):
                    sim = Sim(Scenario(seed=seed), autocorrect=True)
                    sim.learn()
                    shifted = sim.t + 1
                    sim.s.grip_shift(shifted, 1, translation_cm, yaw)
                    sim.run(260)
                    after = [e for e in sim.estimates if e.t - sim.s.start - sim.params.window_seconds >= shifted]
                    self.assertGreaterEqual(len(after), 3)
                    for estimate in after:
                        print(f"    {translation_cm} {yaw} seed {seed}: passed {estimate.passed} "
                              f"{[r.split(':')[0] for r in estimate.reasons]}, lr {estimate.lr_cm:.2f} cm, "
                              f"grip {estimate.grip_cm[1]:.2f} cm {estimate.grip_deg[1]:.1f} deg, "
                              f"yaw pos {estimate.yaw_pos_deg:+.2f} ori {estimate.yaw_ori_deg:+.2f}")
                    self.assertLessEqual(sum(e.passed for e in after), allowed)
                    self.assertEqual(sim.calibrator.corrections, [])

    def test_missing_or_poorly_tracked_hand_is_rejected(self):
        for low_confidence, reason in ((False, "hand_not_tracked"), (True, "low_joint_confidence")):
            with self.subTest(low_confidence=low_confidence):
                sim = Sim(Scenario(seed=7))
                sim.learn()
                lost = sim.t + 1
                sim.s.lose_hand(lost, lost + 1000, 1, low_confidence)
                sim.run(150)
                after = [e for e in sim.estimates if e.t - sim.s.start - sim.params.window_seconds >= lost]
                self.assertGreaterEqual(len(after), 1)
                for estimate in after:
                    self.assertFalse(estimate.passed)
                    self.assertTrue(any(r.startswith("too few right-hand samples") for r in estimate.reasons))
                self.assertGreater(sim.monitor.sample_stats[reason], 1000)

    def test_moving_head_is_rejected(self):
        sim = Sim(Scenario(seed=8))
        sim.learn()
        sim.s.turn(sim.t + 1, sim.t + 1000, 20.0)
        sim.run(150)
        self.assertGreater(sim.monitor.sample_stats["head_moving"], 3000)
        last = sim.estimates[-1]
        self.assertFalse(last.passed)
        self.assertTrue(last.data_limited, last.reasons)

    def test_base_station_change_restarts_the_window(self):
        sim = Sim(Scenario(seed=9))
        sim.learn()
        changed = sim.t + 30
        sim.s.relevel(changed, 1.5, -0.8)
        sim.run(35)
        self.assertEqual(sim.monitor.invalid_reason, "base station moved")
        self.assertTrue(all(pair.t >= sim.s.start + changed + sim.params.base_quiet_seconds for pair in sim.monitor.pairs))
        self.assertGreater(sim.monitor.sample_stats["base station moved"], 100)
        sim.run(200)
        passed = sim.passed_after(changed + sim.params.base_quiet_seconds)
        self.assertGreaterEqual(len(passed), 2)
        for estimate in passed:
            print(f"    pitch {estimate.pitch_deg:+.2f} roll {estimate.roll_deg:+.2f} (positions), "
                  f"pitch {estimate.pitch_ori_deg:+.2f} roll {estimate.roll_ori_deg:+.2f} (orientations)")
            # A tilt isn't in the yaw + translation model, which absorbs a little of it as yaw.
            assert_matches_truth(self, sim, estimate, cm=0.6, deg=0.8)
            self.assertAlmostEqual(estimate.pitch_deg, 1.5, delta=0.5)
            self.assertAlmostEqual(estimate.roll_deg, -0.8, delta=0.5)

    def test_autocorrect_closes_the_loop(self):
        sim = Sim(Scenario(seed=10), autocorrect=True, correction_interval=60.0)
        sim.learn()
        baseline = dict(sim.monitor.baseline)
        sim.s.plant_drift(sim.t + 1, 1.5, (2.5, 0.0, -1.5))
        sim.run(400)
        corrections = sim.calibrator.corrections
        self.assertEqual(len(corrections), 1, corrections)
        self.assertEqual(corrections[0]["blend_seconds"], 2.0)
        record = sim.monitor.last_correction
        self.assertTrue(record["accepted"])
        vector, yaw = sim.s.true_drift_at(np.array(sim.estimates[-1].centroid))
        print(f"    after correction: {np.round(vector, 3)} cm, yaw {yaw:+.3f} deg")
        self.assertLess(np.linalg.norm(vector), 0.5)
        self.assertLess(abs(yaw), 0.3)
        self.assertIs(sim.monitor.learning, None)
        self.assertEqual(sim.monitor.baseline["learned_at"], baseline["learned_at"])
        later = [e for e in sim.estimates if e.passed and e.t >= corrections[0]["time"] + sim.params.window_seconds]
        self.assertTrue(later)
        self.assertTrue(all(not e.over_threshold(sim.params) for e in later))
        self.assertTrue(any("corrected" in text for text in sim.spoken))

    def test_large_drift_is_corrected_in_capped_steps(self):
        sim = Sim(Scenario(seed=11), autocorrect=True, correction_interval=60.0)
        sim.learn()
        sim.s.plant_drift(sim.t + 1, -4.0, (6.0, 0.0, 3.0))
        sim.run(600)
        corrections = sim.calibrator.corrections
        self.assertGreaterEqual(len(corrections), 2, corrections)
        self.assertEqual(sim.calibrator.rejected, [])
        yaws = [math.degrees(2 * math.atan2(c["rotation"][2], c["rotation"][0])) for c in corrections]
        sent = [np.linalg.norm(c["translation"]) * 100 for c in corrections]
        shifts = [r["shift_cm"] for r in sim.correction_records]
        print(f"    correction yaws {np.round(yaws, 3)} deg, shifts at the controllers {np.round(shifts, 3)} cm, "
              f"translations sent {np.round(sent, 3)} cm")
        self.assertTrue(abs(yaws[0]) > 2.99 or sent[0] > 4.99 or shifts[0] > 4.99,
                        "the first correction should be at a cap")
        vector, yaw = sim.s.true_drift_at(np.array(sim.estimates[-1].centroid))
        print(f"    after {len(corrections)} corrections: {np.round(vector, 3)} cm, yaw {yaw:+.3f} deg")
        self.assertLess(np.linalg.norm(vector), 0.6)
        self.assertLess(abs(yaw), 0.3)

    def test_calibration_change_relearns_but_lock_and_own_corrections_dont(self):
        sim = Sim(Scenario(seed=12))
        sim.learn()
        first = sim.monitor.baseline["learned_at"]
        sim.calibrator.lock_events += 1
        sim.calibrator.changed_at += 1
        sim.run(10)
        self.assertIs(sim.monitor.learning, None)
        self.assertIn("base station lock", sim.monitor.invalid_reason)
        sim.calibrator.changed_at += 1
        sim.run(6)
        self.assertIsNotNone(sim.monitor.learning)
        self.assertEqual(sim.monitor.learning["reason"], "Space Calibrator calibrated")
        sim.run(120)
        self.assertIs(sim.monitor.learning, None)
        self.assertNotEqual(sim.monitor.baseline["learned_at"], first)

    def test_other_controller_than_in_the_baseline_is_rejected(self):
        sim = Sim(Scenario(seed=14))
        sim.learn()
        self.assertEqual(sim.monitor.baseline["controllers"], {"left": "LHR-L", "right": "LHR-R"})
        sim.monitor.set_steamvr(True, {"left": {"serial": "LHR-L"}, "right": {"serial": "LHR-SPARE"}})
        sim.run(70)
        last = sim.estimates[-1]
        self.assertFalse(last.passed)
        self.assertTrue(any(r.startswith("controller changed since the baseline: right") for r in last.reasons))

    def test_status_is_json(self):
        sim = Sim(Scenario(seed=13))
        sim.learn()
        sim.run(70)
        status = sim.monitor.status()
        text = de.dumps(status)
        self.assertIn('"state": "monitoring"', text)
        self.assertGreater(status["gate_stats"]["samples"]["accepted"], 500)
        rows = (sim.dir / "drift.csv").read_text().splitlines()
        self.assertEqual(rows[0].split(",")[:4], dm.CSV_COLUMNS[:4])
        self.assertGreaterEqual(len(rows), 2)


if __name__ == "__main__":
    unittest.main()
