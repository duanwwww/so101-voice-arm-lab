"""Passive contact math, including the independent E check and pivot degeneracies."""

from copy import deepcopy
import json
import unittest

import numpy as np

from arm_lab.contact_survey import GRID, NEAR_GRID, build_survey, fit_pivot, three_pose_pivot


def rotation(x_deg, z_deg):
    x, z = np.deg2rad([x_deg, z_deg])
    rx = [[1., 0., 0.], [0., np.cos(x), -np.sin(x)], [0., np.sin(x), np.cos(x)]]
    rz = [[np.cos(z), -np.sin(z), 0.], [np.sin(z), np.cos(z), 0.], [0., 0., 1.]]
    return np.asarray(rz) @ rx


class SurveyTests(unittest.TestCase):
    offset = np.array([7.8, -4.2, 12.0])
    origin = np.array([131., -65., 8.])
    # Paper i increases towards base -X. Paper j climbs a tilted plane.
    basis = np.array([[-1., 0., 0.], [0., np.cos(.1), np.sin(.1)]])

    def touch(self, xyz, angles):
        r = rotation(*angles)
        return {"origin_base_mm": (xyz - r @ self.offset).tolist(), "rotation_base_from_tool": r.tolist()}

    def setUp(self):
        self.xyz = {k: self.origin + 48. * np.asarray(grid) @ self.basis for k, grid in GRID.items()}
        self.a = [self.touch(self.xyz["A"], a) for a in [(0, 0), (25, 30), (-25, 40), (32, -35)]]
        self.rest = {k: self.touch(self.xyz[k], (3, 12)) for k in ("B", "P", "E")}

    def build(self):
        return build_survey(self.a, self.rest, paper_sha256="paper", block_sha256="block")

    def test_exact_pivot_independent_grid_and_height(self):
        # TOP placed slightly off E on a sloping table; real vertical height is 25 mm.
        self.rest["TOP"] = self.touch(self.origin + self.basis[1] * 4. + [0., 0., 25.], (8, -15))
        result = json.loads(json.dumps(self.build(), allow_nan=False))
        np.testing.assert_allclose(result["pivot"]["tip_offset_local_mm"], self.offset)
        np.testing.assert_allclose(result["pivot"]["anchor_base_mm"], self.xyz["A"])
        self.assertLess(max(result["pivot"]["leave_one_out_mm"]), 1e-8)
        self.assertLess(result["check_E_error_mm"], 1e-8)
        self.assertAlmostEqual(result["cube_height_mm"], 25.)
        self.assertEqual(result["survey"]["check"][0]["grid_ij"], [0, 0])
        self.assertEqual([p["label"] for p in result["survey"]["fit"]], ["A", "B", "P"])
        for row in result["survey"]["fit"] + result["survey"]["check"]:
            np.testing.assert_allclose(row["base_xyz_mm"], self.xyz[row["label"]])

    def test_survey_available_before_top(self):
        self.assertIsNone(self.build()["cube_height_mm"])

    def test_near_grid_enclosing_offset_check_point(self):
        xyz = {k: self.origin + 48. * np.array(ij) @ self.basis for k, ij in NEAR_GRID.items()}
        rest = {k: self.touch(xyz[k], (3, 12)) for k in ("B", "P", "E")}
        rest["TOP"] = self.touch(xyz["E"] + [0., 0., 25.], (2, 15))
        def run(grid):
            return build_survey(self.a, rest, paper_sha256="paper", block_sha256="block", grid_points=grid)
        r = run(NEAR_GRID)
        self.assertLess(r["check_E_error_mm"], 1.e-8)
        self.assertAlmostEqual(r["cube_height_mm"], 25.)
        for row in r["survey"]["fit"] + r["survey"]["check"]:
            self.assertEqual(row["grid_ij"], NEAR_GRID[row["label"]])
            np.testing.assert_allclose(row["base_xyz_mm"], xyz[row["label"]])
        with self.assertRaisesRegex(ValueError, "grid triangle"):
            run(GRID)

    def test_grid_layout_rejects_degenerate_triangle_and_boundary_check(self):
        for changes, message in [({"P": [0,-2]}, "collinear"), ({"E": [-1,-1]}, "strictly inside"),
                                 ({"E": [-3,0]}, "strictly inside")]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                build_survey(self.a, self.rest, paper_sha256="p", block_sha256="b",
                             grid_points={**NEAR_GRID, **changes})

    def test_too_few_poses_one_axis_or_tiny_excitation(self):
        with self.assertRaisesRegex(ValueError, "3"):
            fit_pivot(self.a[:2])
        result = fit_pivot(self.a[:3])
        np.testing.assert_allclose(result["tip_offset_local_mm"], self.offset)
        self.assertIsNone(result["additional_A_within_tolerance"])
        for angles in [[(0, v) for v in (0, 15, 38, 72, 94)],
                       [(0, 0), (.05, .02), (-.03, .01), (.01, -.01)]]:
            with self.assertRaisesRegex(ValueError, "orientations"):
                fit_pivot([self.touch(self.xyz["A"], a) for a in angles])

    def test_triplet_is_selected_by_orientation_without_fitting_validation_origins(self):
        base = three_pose_pivot(self.a)
        outside = base["additional_indices_one_based"][0]-1
        self.a[outside]["origin_base_mm"][2] += 12.
        result = three_pose_pivot(self.a)
        self.assertEqual(result["fit_indices_one_based"], base["fit_indices_one_based"])
        np.testing.assert_allclose(result["tip_offset_local_mm"], base["tip_offset_local_mm"])
        self.assertFalse(result["additional_A_within_tolerance"])

    def test_heldout_subset_needs_independent_rotation_axes(self):
        weak = [self.touch(self.xyz["A"], (0, z)) for z in (0, 45, 90)]
        with self.assertRaisesRegex(ValueError, "orientations"):
            fit_pivot(weak + [self.a[1]])

    def test_one_bad_touch_fails_independent_pivot_test(self):
        self.a[-1]["origin_base_mm"][0] += 6.
        with self.assertRaisesRegex(ValueError, "touches disagree"):
            fit_pivot(self.a)

    def test_shifted_check_does_not_participate_in_fit(self):
        self.rest["E"]["origin_base_mm"][2] += 6.
        with self.assertRaisesRegex(ValueError, "independent"):
            self.build()

    def test_mistaken_grid_label_or_top_contact(self):
        old = deepcopy(self.rest["P"])
        self.rest["P"]["origin_base_mm"][2] += 90.
        with self.assertRaisesRegex(ValueError, "grid triangle"):
            self.build()
        self.rest["P"] = old
        self.rest["TOP"] = self.touch(self.origin - [0, 0, 1], (0, 0))
        with self.assertRaisesRegex(ValueError, "above"):
            self.build()

    def test_malformed_or_reflected_rotation(self):
        self.a[0]["rotation_base_from_tool"] = np.diag([1., 1., -1.]).tolist()
        with self.assertRaisesRegex(ValueError, "rotation"):
            fit_pivot(self.a)
        self.a[0].pop("origin_base_mm")
        with self.assertRaisesRegex(ValueError, "origin"):
            fit_pivot(self.a)


if __name__ == "__main__":
    unittest.main()
