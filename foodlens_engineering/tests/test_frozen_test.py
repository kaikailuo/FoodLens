"""Synthetic checks, without loading production Test labels or checkpoints."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from foodlens.runtime import write_json, write_jsonl
from scripts.ensemble import sha
from scripts.frozen_inference import nutrition
from scripts.frozen_score import seal
from scripts.frozen_test import load_lock


class FrozenTestChecks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rgb = self.root/"rgb"
        self.paths = [rgb/f"{task}-test.jsonl" for task in ("caption", "nutrition")]
        self.refs = self.root/"truth"
        self.refs.write_text("sealed synthetic references")
        self.ids = ["one", "two"]
        for path in self.paths:
            write_jsonl(path, [dict(id=k, image=k+".png") for k in self.ids])
        self.plan = dict(inputs={str(path): sha(path) for path in self.paths+[self.refs]},
                         runner_files={}, caption={"n": 2},
                         nutrition=dict(n=2, threshold=.25, vote_weight=.12, total_shares=[1.]*5))
        self.lock = self.root/"freeze.json"
        write_json(self.lock, self.plan)
        (self.root/"freeze.sha256").write_text(sha(self.lock))

    def test_freeze_detects_input_or_setting_changes(self):
        self.assertEqual(load_lock(self.root), self.plan)
        self.paths[0].write_text("{}")
        with self.assertRaisesRegex(ValueError, "manifest"):
            load_lock(self.root)
        self.lock.write_text("{}")
        with self.assertRaisesRegex(ValueError, "lock changed"):
            load_lock(self.root)

    def test_result_sealing_checks_full_id_population(self):
        pred = self.root/"predictions.jsonl"
        rows = [dict(id=k, caption="rice") for k in self.ids]
        for bad in (rows[:1], rows+rows[:1], rows+[dict(id="extra", caption="x")]):
            write_jsonl(pred, bad)
            with self.assertRaises(ValueError):
                seal(self.root, self.plan, "caption", pred, self.refs)
        write_jsonl(pred, rows)
        seal(self.root, self.plan, "caption", pred, self.refs)
        rows[0]["caption"] = "other"
        write_jsonl(pred, rows)
        with self.assertRaisesRegex(ValueError, "changed"):
            seal(self.root, self.plan, "caption", pred, self.refs)

    def test_all_sources_failed_neural_fallback_and_no_overwrite(self):
        for key in ("C", "D", "E", "F", "hybrid"):
            path = self.root/f"{key}.jsonl"
            write_jsonl(path, [dict(id=k, raw="", status="inference_failed", source=key) for k in self.ids])
            write_json(self.root/f"{key}.done.json", dict(freeze=sha(self.lock), sha256=sha(path)))
        for area in ("features", "large"):
            write_json(self.root/f"{area}-scores.json",
                       dict(ids=self.ids, freeze=sha(self.lock), vocabulary=["rice"],
                            presence=[[.9], [.85]], mass=[[55.3], [40.7]],
                            totals=[[55., 70., 2., 1., 12.], [41., 60., 1., 0., 10.]]))
        nutrition(self.plan, self.root)
        rows = [json.loads(s) for s in (self.root/"nutrition.jsonl").read_text().splitlines()]
        self.assertEqual([row["id"] for row in rows], self.ids)
        self.assertEqual(rows[0]["record"]["items"][0]["weight_g"], 55.3)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            nutrition(self.plan, self.root)
        (self.root/"C.jsonl").write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            nutrition(self.plan, self.root)


if __name__ == "__main__":
    unittest.main()
