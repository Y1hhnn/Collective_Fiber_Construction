"""Local tests. Use the Robotarium Python environment, never a remote runtime."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import build
import review


class MockRobot:
    TIME_STEP = 0.033
    BOUNDARIES = [-1.6, 1.6, -1.0, 1.0]  # hardware returned a list on HW3

    def __init__(self, number_of_robots, initial_conditions, **kwargs):
        self.x = initial_conditions.copy()
        self.u = []

    def get_poses(self):
        return self.x.copy()

    def get_encoders(self):
        return np.zeros((2, 4))

    def set_velocities(self, ids, u):
        self.u.append(u.copy())

    def step(self):
        self.x[0, 0] = self.x[0, 1] + 0.16

    def debug(self):
        pass


class TestField(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        self.root = Path(tmp.name)
        os.chdir(self.root)
        self.rows = build.build(self.root / "submit")
        spec = importlib.util.spec_from_file_location(
            "field_pilot", self.root / "submit" / self.rows[0]["script"]
        )
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)

    def test_guards_and_missing_telemetry(self):
        with patch.object(self.mod.robotarium, "Robotarium", MockRobot):
            self.mod.run(False, False, "test_double")
        (self.root / "meta.json").unlink()
        m, d = review.read(self.root)
        self.assertEqual(m["status"], "guard")
        self.assertTrue(np.isnan(d["gyro"]).all())
        self.assertEqual(m["missing_sensor_frames"]["gyro"], 2)
        self.assertTrue((d["command"][:, :, -1] == 0).all())
        self.assertIn("clearance", review.check(m, d))
        with self.assertRaises(FileExistsError):
            self.mod.run(False, False)

    def test_bad_pose(self):
        class Bad(MockRobot):
            def get_poses(self):
                self.x[0, 0] = np.nan
                return self.x

        with patch.object(self.mod.robotarium, "Robotarium", Bad):
            self.mod.run(False, False, "test_double")
        m, d = review.read(self.root)
        self.assertEqual(m["status"], "invalid_pose")
        self.assertTrue((d["command"] == 0).all())

    def test_filter_failure(self):
        def failed(*args, **kw):
            return lambda u, x: np.full_like(u, np.nan)

        with patch.object(self.mod.robotarium, "Robotarium", MockRobot), patch.object(
            self.mod, "create_uni_barrier_certificate_with_boundary", failed
        ):
            self.mod.run(False, False, "test_double")
        m, d = review.read(self.root)
        self.assertEqual(m["status"], "filter_failure")
        self.assertTrue((d["command"] == 0).all())

    def test_matched_conditions(self):
        self.assertEqual(len(self.rows), 5)
        for i in (1, 3):
            left, right = self.rows[i : i + 2]
            for key in ("seed", "passes", "segments", "sidestep"):
                self.assertEqual(left[key], right[key])
            self.assertTrue(left["sidestep"])
            self.assertEqual(
                {left["observation"], right["observation"]}, {"FullHistory", "MaskOld"}
            )
            self.assertEqual(left["segments"], 1152)
        for row in self.rows:
            text = (self.root / "submit" / row["script"]).read_text()
            for key in (
                "surface_study",
                "examples.robotarium",
                "skip_initialization",
                "_errors",
                "_iteration",
            ):
                self.assertNotIn(key, text)

    def test_mask_filters_only_older_peer_traces(self):
        for row in self.rows[2:4]:
            spec = importlib.util.spec_from_file_location(
                "field_mask", self.root / "submit" / row["script"]
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertTrue(mod.YIELD)
            band = [(3.5, 1, 0)] * 4 + [(4.5, 0, 0), (4.5, 2, 1), (5.5, 3, 2), (15.5, 0, 0)]
            self.assertEqual(mod.visible_traces(band, 0, 1, 4), [4.5, 4.5, 5.5])
            poses = mod.start_poses().T.tolist()
            poses[0][:2] = mod.xy(4, 24)
            for load, direction in [(0, -1), (1, 1)]:
                sheet = mod.ObservedSheet()
                sheet.paths[0] = [4] * 25
                sheet.done[23] = band.copy()
                sheet.noise[4][0] = (1.0, 0.6)
                sheet.heading[0] = 1
                sheet.loads[mod.edge_for(4, 24, -1, -1)] = load
                sheet.propose(0, 0, poses)
                self.assertEqual(sheet.attempts[0][10], 3)
                self.assertEqual(sheet.requests[0][-2:], (direction, 3))
                self.assertEqual(sheet.done[23], band)

    def test_pilot_with_real_simulator(self):
        self.mod.run(False, False, "local_simulation")
        m, d = review.read(self.root)
        self.assertEqual(m["status"], "complete")
        self.assertEqual(m["recorded_segments"], 192)
        self.assertEqual(review.check(m, d), [])
        self.assertTrue((review.match(m, d, self.root) == 0).all())
        d["attempts"][0, 10] += 1
        self.assertIn("trace_mismatch", review.check(m, d))
        d["events"][0, 8] = 1.0
        self.assertIn("arrival_error", review.check(m, d))
        m["seed"] += 1
        with self.assertRaises(ValueError):
            review.match(m, d, self.root)


if __name__ == "__main__":
    unittest.main()
