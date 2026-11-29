"""Offline geometry and failure-boundary tests; never open actual cameras or motors."""
import copy
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import httpx
import numpy as np

from arm_lab.real_vision import CameraSource, CapturedFrame, RealVision, fit_calibration, load_calibration


def spec():
    def point(u, v):
        return {"pixel": [u,v], "xy_mm": [100+u, v-50]}
    return {"schema_version": 1, "source_id": "usb:dshow:1", "image_size": [100,100],
            "plane_z_mm": 24, "max_error_mm": 2, "max_reference_drift_px": 2,
            "fit_points": [point(10,10), point(90,10), point(90,90), point(10,90)],
            "validation_points": [point(30,30), point(65,65)],
            "station_regions_mm": {"measured_left": [[110,-40],[155,-40],[155,40],[110,40]]}}


def frame(*, pixel=(40,40), source_id="usb:dshow:1", size=(100,100)):
    image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    x,y = pixel
    image[y:y+10, x:x+10] = (0,0,255)
    return CapturedFrame(image, source_id, 123456.0)


class RealVisionTests(unittest.TestCase):
    def test_uncalibrated_uses_bgr_colors_but_never_invents_coordinates_or_success(self):
        image = frame()
        image.bgr[65:75,65:75] = (255,0,0)  # Blue must not become a red candidate.
        scene, annotated = RealVision(None).analyze(image)
        self.assertEqual(len(scene["objects"]),1)
        obj = scene["objects"][0]
        self.assertEqual(obj["box"],[40,40,10,10])
        self.assertEqual(obj["kind"], "red_color_candidate")
        self.assertNotIn("color", obj)
        self.assertIsNone(obj["slot"])
        self.assertNotIn("xy_mm",obj)
        self.assertFalse(scene["calibrated"])
        self.assertIsNone(scene["holding"])
        self.assertEqual(scene["task_completion"],"unknown")
        self.assertEqual(scene["grasp_verification"],"unknown")
        self.assertEqual(annotated.shape,image.bgr.shape)

    def test_explicit_bgr_colors_keep_kind_correct_and_uncalibrated_geometry_unknown(self):
        captured = frame(pixel=(10, 20))
        captured.bgr[20:30, 35:45] = (255, 0, 0)
        captured.bgr[20:30, 60:70] = (0, 255, 255)
        scene, _ = RealVision(None, colors=["red", "blue", "yellow"]).analyze(
            captured, target_on_calibrated_plane=True)
        self.assertEqual([obj["color"] for obj in scene["objects"]], ["red", "blue", "yellow"])
        self.assertEqual([obj["kind"] for obj in scene["objects"]],
                         ["red_color_candidate", "blue_color_candidate", "yellow_color_candidate"])
        self.assertFalse(scene["calibrated"])
        self.assertEqual(scene["calibration_reason"], "missing_calibration")
        for obj in scene["objects"]:
            self.assertNotIn("xy_mm", obj)
            self.assertNotIn("plane_z_mm", obj)
            self.assertIsNone(obj["slot"])
        self.assertIsNone(scene["holding"])
        self.assertEqual(scene["grasp_verification"], "unknown")

    def test_workspace_filters_same_color_fixture_without_coordinate_shift(self):
        captured = frame()
        captured.bgr[5:25, 5:25] = (0, 0, 255)
        captured.bgr[40:50, 65:75] = (0, 0, 255)
        scene, _ = RealVision(None, colors=["red"], workspace_roi=[30, 30, 69, 69]).analyze(captured)
        self.assertEqual(len(scene["objects"]), 1)
        self.assertEqual(scene["objects"][0]["pixel"], [44, 44])
        self.assertNotIn("xy_mm", scene["objects"][0])
        self.assertEqual(scene["detection"]["workspace_roi"], [30, 30, 69, 69])
        self.assertEqual(scene["detection"]["roi_format"], "inclusive_xyxy")

    def test_blue_workspace_keeps_existing_calibration_frame_and_validation_requirements(self):
        cal = fit_calibration(spec())
        captured = frame()
        captured.bgr[40:50, 40:50] = (255, 0, 0)
        vision = RealVision(None, cal, colors=["blue"], workspace_roi=(30, 30, 60, 60))
        scene, _ = vision.analyze(captured)
        self.assertNotIn("xy_mm", scene["objects"][0])
        scene, _ = vision.analyze(captured, target_on_calibrated_plane=True, reference_pixels=cal.fit_pixels)
        self.assertTrue(scene["calibrated"])
        np.testing.assert_allclose(scene["objects"][0]["xy_mm"], [144, -6], atol=1e-6)
        self.assertEqual(scene["objects"][0]["kind"], "blue_color_candidate")

    def test_invalid_detection_configuration_rejects_before_accessing_devices(self):
        with patch("arm_lab.real_vision.cv2.VideoCapture") as capture, patch("arm_lab.real_vision.httpx.stream") as stream:
            for kwargs in ({"colors": ["green"]}, {"colors": []}, {"workspace_roi": [0, 0, -1, 10]}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    RealVision(CameraSource(device=1), **kwargs)
            capture.assert_not_called()
            stream.assert_not_called()
        vision = RealVision(None, workspace_roi=[0, 0, 99, 99])
        with self.assertRaises(ValueError):
            vision.analyze(frame(size=(80, 80)))

    def test_fit_and_independent_validation_use_millimetres(self):
        sample = spec()
        sample["validation_points"][0]["xy_mm"][0] += 1.5
        cal = fit_calibration(sample)
        self.assertAlmostEqual(cal.report["validation_max_error_mm"],1.5,places=5)
        self.assertAlmostEqual(cal.report["validation_rmse_mm"],1.5/np.sqrt(2),places=5)
        vision = RealVision(None,cal)
        scene,_ = vision.analyze(frame(),target_on_calibrated_plane=True,reference_pixels=cal.fit_pixels)
        self.assertTrue(scene["calibrated"])
        obj = scene["objects"][0]
        np.testing.assert_allclose(obj["xy_mm"],[144,-6],atol=1e-6)
        self.assertEqual(obj["plane_z_mm"],24)
        self.assertEqual(obj["slot"],"measured_left")
        self.assertEqual(scene["task_completion"],"unknown")

    def test_calibration_never_replaces_missing_current_geometric_checks(self):
        cal = fit_calibration(spec())
        vision = RealVision(None,cal)
        cases = [
            (frame(),{},"fixed_references_not_checked"),
            (frame(),{"reference_pixels":cal.fit_pixels},"target_plane_not_confirmed"),
            (frame(),{"reference_pixels":cal.fit_pixels+5,"target_on_calibrated_plane":True},"fixed_references_moved"),
            (frame(source_id="usb:dshow:2"),{},"source_changed"),
            (frame(size=(120,100)),{},"resolution_changed"),
        ]
        for captured,kwargs,reason in cases:
            with self.subTest(reason=reason):
                scene,_=vision.analyze(captured,**kwargs)
                self.assertFalse(scene["calibrated"])
                self.assertEqual(scene["calibration_reason"],reason)
                self.assertNotIn("xy_mm",scene["objects"][0])
                self.assertIsNone(scene["objects"][0]["slot"])

    def test_no_extrapolation_or_partial_target_mapping(self):
        cal=fit_calibration(spec())
        for pixel,reason in [((2,40),"outside_calibrated_region"),((0,40),"truncated_candidate")]:
            with self.subTest(reason=reason):
                scene,_=RealVision(None,cal).analyze(frame(pixel=pixel),target_on_calibrated_plane=True,
                                                    reference_pixels=cal.fit_pixels)
                obj=scene["objects"][0]
                self.assertNotIn("xy_mm",obj)
                self.assertIsNone(obj["slot"])
                self.assertEqual(obj["mapping_reason"],reason)

    def test_unmeasured_or_overlapping_stations_are_not_named(self):
        for regions in ({}, {"A":[[110,-40],[190,-40],[190,40],[110,40]],
                            "B":[[110,-40],[190,-40],[190,40],[110,40]]}):
            sample=spec()
            sample["station_regions_mm"]=regions
            cal=fit_calibration(sample)
            scene,_=RealVision(None,cal).analyze(frame(),target_on_calibrated_plane=True,
                                                reference_pixels=cal.fit_pixels)
            self.assertIn("xy_mm",scene["objects"][0])
            self.assertIsNone(scene["objects"][0]["slot"])

    def test_rejects_invalid_fitting_and_leaked_validation(self):
        changes = [
            ("fit_points",spec()["fit_points"][:3]),
            ("fit_points",[{"pixel":[x,x],"xy_mm":[x,0]} for x in (10,20,30,40)]),
            ("validation_points",[]),
            ("validation_points",[copy.deepcopy(spec()["fit_points"][0])]),
            ("validation_points",[{"pixel":[30,30],"xy_mm":[1000,1000]}]),
            ("plane_z_mm",float("nan")),
            ("image_size",[90,90]),
        ]
        for key,value in changes:
            with self.subTest(key=key,value=value):
                sample=spec()
                sample[key]=value
                with self.assertRaises(ValueError):
                    fit_calibration(sample)

    def test_load_refits_from_measurements_instead_of_trusting_saved_matrix(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"calibration.json"
            sample=spec()
            sample["homography"]=[[0,0,999],[0,0,999],[0,0,1]]
            path.write_text(json.dumps(sample),encoding="utf-8")
            cal=load_calibration(path)
            self.assertLess(cal.report["validation_max_error_mm"],1e-6)

    def test_camera_construction_never_opens_or_scans_devices(self):
        with patch("arm_lab.real_vision.cv2.VideoCapture") as capture:
            source=CameraSource(device=1)
            source.close()
            for kwargs in ({},{"device":-1},{"device":1,"mjpeg_url":"http://localhost/a"},
                           {"mjpeg_url":"https://example.com/a"},{"mjpeg_url":"http://example.com/a"}):
                with self.assertRaises(ValueError):
                    CameraSource(**kwargs)
            capture.assert_not_called()

    def test_local_mjpeg_decodes_bounded_jpeg_without_opening_usb(self):
        ok,jpeg=cv2.imencode(".jpg",frame().bgr)
        self.assertTrue(ok)
        response=httpx.Response(200,content=b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+jpeg.tobytes())
        with patch("arm_lab.real_vision.httpx.stream",return_value=nullcontext(response)),patch("cv2.VideoCapture") as cap:
            captured=CameraSource(mjpeg_url="http://127.0.0.1:8780/stream/1").read()
            self.assertEqual(captured.bgr.shape,(100,100,3))
            self.assertEqual(captured.source_id,"mjpeg:http://127.0.0.1:8780/stream/1")
            cap.assert_not_called()


if __name__ == "__main__":
    unittest.main()
