"""Offline tests only: no camera, serial port, model, or motor access."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from arm_lab.real_vision import CapturedFrame, fit_calibration
from arm_lab.turn_vision import LocalWristJacobian, TurnVision, VisionEvidenceError


def sample(x, y, *, z=30., frame_id=None, pixel_error=(0., 0.)):
    xy = np.array([x, y])
    pixel = np.array([300., 200.]) + np.array([[-2., .4], [.2, 1.5]]) @ xy + pixel_error
    return {"tool_xyz_mm": [100+x, 20+y, z], "tool_rotation": np.eye(3).tolist(),
            "object_pixel": pixel.tolist(), "frame_id": frame_id or f"{x}:{y}:{z}"}


def fitted():
    return LocalWristJacobian.fit([sample(0, 0), sample(10, 0), sample(0, 10)],
                                  [sample(4, 5)], source_id="wrist", image_size=[640, 480])


class LocalWristJacobianTests(unittest.TestCase):
    def test_measured_motion_fit_correct_sign_and_heldout_report(self):
        model = fitted()
        np.testing.assert_allclose(model.jacobian_px_per_mm, [[-2., .4], [.2, 1.5]], atol=1e-10)
        desired = np.array([300., 200.]) + model.jacobian_px_per_mm @ [3., -4.]
        result = model.correct([300., 200.], desired, [100., 20., 30.], np.eye(3))
        np.testing.assert_allclose(result["delta_xy_mm"], [3., -4.], atol=1e-10)
        self.assertIsNone(result["object_xy_mm"])
        self.assertFalse(result["height_or_contact_verified"])
        self.assertFalse(model.report["global_base_mapping"])
        self.assertEqual(model.report["check_count"], 1)
        self.assertLess(model.report["check_errors_mm"][0], 1e-10)
        self.assertGreater(model.uncertainty_mm, 0.)
        self.assertEqual(json.loads(json.dumps(model.to_dict()))["image_size"], [640, 480])

    def test_bounded_relative_correction_and_next_pose_must_stay_local(self):
        model = fitted()
        target = [300., 200.] + model.jacobian_px_per_mm @ [15., 0.]
        step = model.correct([300., 200.], target, [100., 20., 30.], np.eye(3), max_step_mm=5)
        np.testing.assert_allclose(step["delta_xy_mm"], [5., 0.], atol=1e-8)
        self.assertTrue(step["step_clipped"])
        with self.assertRaisesRegex(VisionEvidenceError, "would leave"):
            model.correct([300., 200.], target, [118., 20., 30.], np.eye(3), max_step_mm=5)

    def test_height_orientation_source_and_local_radius_are_checked(self):
        model = fitted()
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        for pose, rot, options in (
            ([100, 20, 34], np.eye(3), {}),
            ([121, 20, 30], np.eye(3), {}),
            ([100, 20, 30], rotation, {}),
            ([100, 20, 30], np.eye(3), {"source_id": "other"}),
            ([100, 20, 30], np.eye(3), {"image_size": [1280, 720]}),
        ):
            with self.subTest(pose=pose, options=options), self.assertRaises(VisionEvidenceError):
                model.correct([300, 200], [302, 202], pose, rot, **options)

    def test_collinear_and_tiny_pose_excitation_not_accepted(self):
        for fit in ([sample(0, 0), sample(5, 0), sample(10, 0)],
                    [sample(0, 0), sample(.1, 0), sample(0, .1)]):
            with self.subTest(fit=fit), self.assertRaisesRegex(VisionEvidenceError, "independent XY"):
                LocalWristJacobian.fit(fit, [sample(2, 2)], source_id="wrist", image_size=[640, 480])

    def test_independent_check_cannot_be_reused_and_detects_wrong_sign_or_object_motion(self):
        fit = [sample(0, 0), sample(10, 0), sample(0, 10)]
        for check in ([sample(0, 0, frame_id="new_frame")],
                      [sample(4, 5, pixel_error=(20., 10.))],
                      [sample(4, 5, frame_id=fit[0]["frame_id"])]):
            with self.subTest(check=check), self.assertRaises(VisionEvidenceError):
                LocalWristJacobian.fit(fit, check, source_id="wrist", image_size=[640, 480])

    def test_sample_height_or_orientation_changes_reject_affine_xy_fit(self):
        fit = [sample(0, 0), sample(10, 0), sample(0, 10)]
        check = sample(4, 5, z=34.)
        with self.assertRaisesRegex(VisionEvidenceError, "height"):
            LocalWristJacobian.fit(fit, [check], source_id="wrist", image_size=[640, 480])
        check = sample(4, 5)
        check["tool_rotation"] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
        with self.assertRaisesRegex(VisionEvidenceError, "orientation"):
            LocalWristJacobian.fit(fit, [check], source_id="wrist", image_size=[640, 480])


class FakeCamera:
    def __init__(self, points):
        self.points = list(points)
        self.index = 0
        self.count = 1
        self.closed = False
        self.stale = False
        self.frozen = False

    def health(self):
        if not self.frozen:
            self.count += 1
        return {"count": self.count, "age_s": 2.5 if self.stale else .01,
                "error": None, "backend": "dshow", "device": 1, "size": [100, 100]}

    def read(self):
        image = np.zeros((100, 100, 3), np.uint8)
        for x, y in self.points[self.index]:
            image[y:y+10, x:x+10] = [255, 0, 0]
        self.index += 1
        return CapturedFrame(image, "usb:dshow:1", 100. + self.index)

    def close(self):
        self.closed = True


def calibration():
    def point(x, y):
        return {"pixel": [x, y], "xy_mm": [100+x, 50+y]}
    return fit_calibration({"schema_version": 1, "source_id": "usb:dshow:1", "image_size": [100, 100],
                            "plane_z_mm": 25., "max_reference_drift_px": 2.,
                            "fit_points": [point(5, 5), point(95, 5), point(95, 95), point(5, 95)],
                            "validation_points": [point(30, 30)]})


class TurnVisionTests(unittest.TestCase):
    def test_every_turn_captures_three_new_frames_and_target_is_not_cached(self):
        camera = FakeCamera([[p] for p in [(20, 20)] * 3 + [(50, 50)] * 3])
        vision = TurnVision({}, source=camera, health_reader=camera.health)
        first, second = vision.locate(), vision.locate()
        self.assertEqual(first["object_pixel"], [24., 24.])
        self.assertEqual(second["object_pixel"], [54., 54.])
        self.assertEqual(camera.index, 6)
        self.assertEqual(len(set(first["source_frame_ids"] + second["source_frame_ids"])), 6)
        self.assertIsNone(first["object_xy_mm"])
        self.assertFalse(first["usable_for_motion"])
        self.assertEqual(first["mapping_reason"], "missing_calibration")

    def test_current_reference_validation_required_before_base_coordinates(self):
        cal = calibration()
        camera = FakeCamera([[(20, 20)]] * 3)
        vision = TurnVision({"target_on_calibrated_plane": True}, source=camera,
                            calibration=cal, health_reader=camera.health)
        self.assertFalse(vision.locate()["usable_for_motion"])
        camera = FakeCamera([[(20, 20)]] * 3)
        vision = TurnVision({"target_on_calibrated_plane": True}, source=camera, calibration=cal,
                            health_reader=camera.health, reference_locator=lambda frame, cal: cal.fit_pixels)
        result = vision.locate()
        np.testing.assert_allclose(result["object_xy_mm"], [124., 74.], atol=1e-8)
        self.assertTrue(result["usable_for_motion"])
        self.assertIsNotNone(result["uncertainty_mm"])
        self.assertTrue(result["target_plane_is_task_assumption"])

    def test_stale_age_and_repeated_sequence_never_count_as_fresh_observations(self):
        camera = FakeCamera([[(20, 20)]] * 3)
        camera.stale = True
        with self.assertRaisesRegex(VisionEvidenceError, "Stale"):
            TurnVision({}, source=camera, health_reader=camera.health).locate()
        self.assertEqual(camera.index, 0)
        camera.stale, camera.frozen = False, True
        clock = iter(range(20))
        with self.assertRaisesRegex(VisionEvidenceError, "did not advance"):
            TurnVision({}, source=camera, health_reader=camera.health,
                       sleeper=lambda _: None, monotonic=lambda: next(clock)).locate()
        self.assertEqual(camera.index, 1)

    def test_ambiguity_missing_object_and_motion_reject_instead_of_using_old_target(self):
        for points in ([[]], [[(10, 10), (40, 40)]], [[(20, 20)], [(40, 40)], [(60, 60)]]):
            camera = FakeCamera(points)
            with self.subTest(points=points), self.assertRaises(VisionEvidenceError):
                TurnVision({}, source=camera, health_reader=camera.health).locate()

    def test_visible_stable_block_in_jaw_region_does_not_establish_grasp_or_lift(self):
        camera = FakeCamera([[(20, 20)]] * 3)
        result = TurnVision({}, source=camera, health_reader=camera.health).observe_grip(jaw_roi=[10, 10, 40, 40])
        self.assertTrue(result["object_visible"])
        self.assertTrue(result["object_center_in_jaw_roi"])
        self.assertIsNone(result["grasp_verified"])
        self.assertIsNone(result["lift_verified"])

    def test_evidence_images_correspond_to_all_fresh_capture_rows(self):
        camera = FakeCamera([[(20, 20)]] * 3)
        with tempfile.TemporaryDirectory() as directory:
            result = TurnVision({"evidence_dir": directory}, source=camera,
                                health_reader=camera.health).locate()
            paths = [Path(row["frame_path"]) for row in result["frames"]]
            self.assertEqual(len(set(paths)), 3)
            self.assertTrue(all(path.is_file() for path in paths))

    def test_camera_identity_change_between_frames_is_rejected(self):
        camera = FakeCamera([[(20, 20)]] * 3)
        def health():
            row = camera.health()
            if camera.index >= 1:
                row["device"] = 2
            return row
        with self.assertRaisesRegex(VisionEvidenceError, "identity"):
            TurnVision({}, source=camera, health_reader=health).locate()


if __name__ == "__main__":
    unittest.main()
