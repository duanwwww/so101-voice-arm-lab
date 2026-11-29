from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.contact_journal import LEGACY_LAYOUT, load_previous
from scripts.teaching_reader import JOINTS


class ContactResumeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name)
        calibration = {"shoulder": {"id": 1}}
        cal = self.source / "cal.json"
        cal.write_text(json.dumps(calibration), encoding="utf-8")
        self.identity = dict(port="COM11", robot_id="r", paper_sha256="p", block_sha256="b",
                             calibration_sha256=hashlib.sha256(cal.read_bytes()).hexdigest(),
                             layout=deepcopy(LEGACY_LAYOUT))
        self.write("start-registers.json", dict(port="COM11", robot_id="r", status="read_complete",
                   calibration_comparison={"matches_device_registers": True}, local_calibration_path=str(cal),
                   local_calibration=calibration))
        self.write("survey-progress.json", dict(port="COM11", robot_id="r", paper_sha256="p",
                   block_sha256="b", records=[]))
        self.journal = self.source / "contacts.jsonl"
        joints = dict.fromkeys(JOINTS, 0)
        pose = dict(origin_base_mm=[1,2,3], rotation_base_from_tool=[[1,0,0],[0,1,0],[0,0,1]],
                    positions=joints.copy(), torque=joints.copy(), status=joints.copy())
        self.first = dict(point="A", recorded_at=1.1, pose=pose)
        self.log(dict(event="mark", **self.first), dict(event="mark", point="B", recorded_at=1.2, pose=pose),
                 dict(event="undo", point="B"), dict(event="rejected", point="P"))

    def write(self, name, value):
        (self.source / name).write_text(json.dumps(value), encoding="utf-8")

    def log(self, *items):
        self.journal.write_bytes(b"".join((json.dumps(item)+"\n").encode() for item in items))

    def test_stale_snapshot_rejections_undo_and_checkpoint_evidence(self):
        with self.journal.open("ab") as f:
            f.write(b'{"event":')
        raw = self.journal.read_bytes()
        rows, ref = load_previous(self.source, **self.identity)
        self.assertEqual(rows, [self.first])
        self.assertEqual(ref["identity"], self.identity)
        self.assertEqual(ref["uncommitted_tail_bytes"], 9)
        self.assertEqual(ref["complete_events"], 4)
        self.assertEqual(ref["journal_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(self.journal.read_bytes(), raw)

    def test_layout_change_even_with_same_paper_and_arm_rejected(self):
        self.identity["layout"]["B"] = [0, -1]
        with self.assertRaisesRegex(ValueError, "layout"):
            load_previous(self.source, **self.identity)

    def test_changed_calibration_or_robot_rejected(self):
        for field in ("robot_id", "port", "paper_sha256", "block_sha256", "calibration_sha256"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                load_previous(self.source, **dict(self.identity, **{field:"different"}))
        self.write("cal.json", {"shoulder": {"id": 2}})
        with self.assertRaisesRegex(ValueError, "校准"):
            load_previous(self.source, **self.identity)

    def test_second_resume_plus_undo(self):
        rows, ref = load_previous(self.source, **self.identity)
        self.log(dict(event="resume", records=rows, source=ref), dict(event="undo", point="A"))
        (self.source/"survey-progress.json").unlink()
        rows, ref = load_previous(self.source, **self.identity)
        self.assertEqual(rows, [])
        self.assertEqual(ref["complete_events"], 2)

    def test_bad_complete_line_or_unsafe_sample_fails(self):
        with self.journal.open("ab") as f:
            f.write(b"broken\n")
        with self.assertRaisesRegex(ValueError, "5"):
            load_previous(self.source, **self.identity)
        self.first["pose"]["torque"]["gripper"] = 1
        self.log(dict(event="mark", **self.first))
        with self.assertRaisesRegex(ValueError, "报警"):
            load_previous(self.source, **self.identity)
