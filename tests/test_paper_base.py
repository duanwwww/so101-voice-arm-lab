"""Offline comparisons with known synthetic geometry and the recorded no-survey case."""
from copy import deepcopy
import unittest
from pathlib import Path

import numpy as np

from scripts.solve_paper_base import read, solve


class PaperBaseTests(unittest.TestCase):
    def setUp(self):
        self.vision = {'fixed': []}
        self.plane = {'pitch_xy_mm_assumed': [50, 50]}
        self.block = {'registered_top_pixel_to_paper_local_mm': [[1,0,-100],[0,1,-100],[0,0,1]],
                      'registered_top_center_pixels': dict(zip('ABCD', [[50,50],[150,50],[150,150],[50,150]]))}
        # Image i grows toward base +X, image j toward base -Y including a small tilt.
        theta = np.deg2rad(4.)
        self.ij_basis = np.array([[1., 0., 0.], [0., -np.cos(theta), np.sin(theta)]])
        self.origin = np.array([120., 40., 17.5])
        self.scale = 38.7  # Deliberately different from the paper-label convention of 50.
        def anchor(ij):
            return {'grid_ij': ij, 'base_xyz_mm': (self.origin + self.scale*np.array(ij)@self.ij_basis).tolist()}
        self.survey = {'paper_sha256': 'paper-hash', 'block_sha256': 'block-hash',
                       'fit': [anchor(p) for p in [[-1,-1], [1,-1], [-1,1], [1,1]]],
                       'check': [anchor([-.3, .25])]}
        for i in range(6):
            self.vision['fixed'].append({
                'received_at': 1200+i*.25, 'health': {'count':42+i, 'error':None, 'device':2,
                                                      'backend':'dshow','size':[640,480],'age_s':.03},
                'objects': [{'box':[101,104,16,20], 'truncated':False, 'color':'blue'}],
                'top_pixel':[110,115], 'reference_top_pixel':[110,115], 'paper_xy_mm':[10,15],
                'within_fit_footprint': True, 'registration':{'checks':10,'max_error_grid':.03}})

    def run_solver(self):
        return solve(self.vision, self.plane, self.block, self.survey,
                     paper_sha256='paper-hash', block_sha256='block-hash',
                     cube_height_mm=25., clearance_mm=8.)

    def test_known_mirrored_tilted_frame_uses_measured_scale_and_vertical_clearance(self):
        r = self.run_solver()
        self.assertEqual(r['status'], 'geometry_computed')
        self.assertAlmostEqual(r['pitch_mm_per_square'], self.scale)
        self.assertAlmostEqual(r['tilt_deg'], 4.)
        self.assertGreater(r['upward_plane_normal_base'][2], 0)
        np.testing.assert_allclose(r['median_grid_ij'], [.2,.3])
        foot = self.origin + self.scale*np.array([.2,.3])@self.ij_basis
        np.testing.assert_allclose(r['footprint_on_plane_base_xyz_mm'], foot)
        np.testing.assert_allclose(r['cube_top_base_xyz_mm'], foot+[0,0,25])
        np.testing.assert_allclose(r['tip_clearance_point_base_xyz_mm'], foot+[0,0,33])
        self.assertLess(max(r['check_residuals_mm']), 1e-10)
        self.assertFalse(r['usable_for_motion'])

    def test_bad_check_does_not_change_fitted_scale_or_produce_target(self):
        self.survey['check'][0]['base_xyz_mm'][1] += 10
        r = self.run_solver()
        self.assertAlmostEqual(r['pitch_mm_per_square'], self.scale)
        self.assertAlmostEqual(r['check_residuals_mm'][0], 10.)
        self.assertEqual(r['status'], 'rejected')
        self.assertNotIn('tip_clearance_point_base_xyz_mm', r)
    def test_bad_fit_and_missing_original_calibration_are_rejected(self):
        self.survey['fit'][0]['base_xyz_mm'][2] += 22
        r = self.run_solver()
        self.assertGreater(max(r['fit_residuals_mm']), 3.)
        self.assertEqual(r['status'], 'rejected')
        self.assertNotIn('tip_clearance_point_base_xyz_mm', r)
        self.block.pop('registered_top_pixel_to_paper_local_mm')
        with self.assertRaises(KeyError):
            self.run_solver()

    def test_both_query_and_independent_check_must_be_in_supported_hull(self):
        self.survey['fit'].pop()  # Remaining triangle excludes the target but contains check.
        r = self.run_solver()
        self.assertIn('observation outside surveyed fit hull', r['reasons'])
        extra = [.7, .3]
        self.survey['check'][0] = {'grid_ij':extra, 'base_xyz_mm':(self.origin+self.scale*np.array(extra)@self.ij_basis).tolist()}
        self.assertIn('check outside surveyed fit hull', self.run_solver()['reasons'])

    def test_duplicates_collinearity_and_source_mismatches(self):
        initial = deepcopy(self.survey)
        for fail in ('duplicate_grid', 'duplicate_base', 'collinear', 'source_mismatch', 'missing_check'):
            self.survey = deepcopy(initial)
            with self.subTest(fail=fail), self.assertRaises(ValueError):
                if fail.startswith('duplicate'):
                    key = 'grid_ij' if fail == 'duplicate_grid' else 'base_xyz_mm'
                    self.survey['fit'][0][key] = self.survey['check'][0][key]
                elif fail == 'collinear':
                    for i, row in enumerate(self.survey['fit']):
                        row['grid_ij'] = [i, i]
                elif fail == 'missing_check':
                    self.survey['check'].clear()
                else:
                    self.survey['paper_sha256'] = 'wrong'
                self.run_solver()

    def test_rejects_nonfinite_clipped_ambiguous_duplicate_or_wrong_source_frames(self):
        fixed = deepcopy(self.vision['fixed'])
        for failure in ('nan','clipped','ambiguous','same_frame','different_map','bad_registration','unregistered'):
            self.vision['fixed'] = deepcopy(fixed)
            row = self.vision['fixed'][1]
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                if failure == 'nan':
                    row['paper_xy_mm'][0] = float('nan')
                elif failure == 'clipped':
                    row['objects'][0]['truncated'] = True
                elif failure == 'ambiguous':
                    row['objects'].append(deepcopy(row['objects'][0]))
                elif failure == 'same_frame':
                    row['health']['count'] = fixed[0]['health']['count']
                elif failure == 'different_map':
                    row['paper_xy_mm'][0] += 1
                elif failure == 'unregistered':
                    row['within_fit_footprint'] = False
                else:
                    row['registration']['max_error_grid'] = 1
                self.run_solver()

    def test_measured_scale_bounds_frame_spread(self):
        row = self.vision['fixed'][-1]
        row['reference_top_pixel'][0] += 10
        row['paper_xy_mm'][0] += 10
        r = self.run_solver()
        self.assertAlmostEqual(r['max_observed_pair_distance_mm'], self.scale*.2)
        self.assertIn('target is unstable across frames', r['reasons'])

    def test_missing_survey_does_not_generate_base_coordinates(self):
        self.survey = None
        r = self.run_solver()
        self.assertEqual(r['status'], 'missing_survey')
        self.assertNotIn('tip_clearance_point_base_xyz_mm', r)
    def test_actual_six_frames_do_not_imply_a_base_registration(self):
        base = Path(__file__).resolve().parents[1]/'outputs/hardware/20261129'
        path = base/'hover-localize-2053065786/vision.json'
        if not path.exists():
            self.skipTest('Local field recording not present')
        vision, _ = read(path)
        plane, ph = read(base/'grid-plane-01/paper-result.json')
        block, bh = read(base/'grid-plane-01/block-result.json')
        r = solve(vision, plane, block, None, paper_sha256=ph, block_sha256=bh)
        self.assertEqual((r['frames'], r['status']), (6, 'missing_survey'))
        self.assertNotIn('tip_clearance_point_base_xyz_mm', r)


if __name__ == '__main__':
    unittest.main()
