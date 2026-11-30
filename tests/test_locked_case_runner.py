import unittest

from scripts.run_tabletop_locked_case import RUN_ORDER, load_locked_case


class LockedCaseRunnerTests(unittest.TestCase):
    def test_all_eleven_reviewed_cases_normalize_offline(self):
        cases = [load_locked_case(case_id) for case_id in RUN_ORDER]

        self.assertEqual(len(cases), 11)
        self.assertTrue(all(
            row["normalized_plan"]["operation"] == "pick_transfer_place"
            for row in cases))
        self.assertEqual(cases[0]["normalized_plan"]["moves"], [
            {"dx_mm": 10.0, "dy_mm": 0.0}])
        self.assertEqual(cases[8]["normalized_plan"]["moves"], [
            {"dx_mm": -25.0, "dy_mm": 0.0},
            {"dx_mm": 0.0, "dy_mm": 25.0},
        ])

    def test_c02_marks_clarification_as_not_physically_replayed(self):
        case = load_locked_case("C02")

        self.assertFalse(case["clarification_replayed"])
        self.assertEqual(case["normalized_plan"]["moves"], [
            {"dx_mm": 5.0, "dy_mm": 0.0}])

    def test_unknown_case_is_rejected_before_runtime_creation(self):
        with self.assertRaisesRegex(ValueError, "case must be one of"):
            load_locked_case("V99")


if __name__ == "__main__":
    unittest.main()
