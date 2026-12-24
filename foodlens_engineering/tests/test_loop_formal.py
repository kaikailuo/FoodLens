"""Small isolated checks for Test ordering, sealing and frozen normalization."""

import tempfile
from pathlib import Path
import unittest

from foodlens.runtime import write_jsonl
from scripts.loop_formal import seal
from scripts.loop_formal_meal import visual_data
from scripts.frozen_test import read


class FormalChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        folder = Path(self.temp.name)
        self.loc = {"N": folder / "out", "F": folder / "previous"}
        self.plan = {"configuration": {"caption_outputs": {"ce": "ce/beam-0.jsonl"}, "caption_n": 2}}
        self.ordered = [dict(id=k, image=k + ".jpg") for k in ("a", "b")]
        self.manifest = folder / "previous/test/rgb/caption-test.jsonl"
        self.pred = folder / "out/ce/beam-0.jsonl"
        self.records = [dict(id=k, caption="bowl", status="ok") for k in ("a", "b")]
        write_jsonl(self.manifest, self.ordered)
        write_jsonl(self.pred, self.records)
        (self.loc["N"] / "freeze.json").write_text("{}")

    def test_reject_reordering_missing_extra_and_duplicate(self):
        for records in (
            self.records[::-1],
            self.records[:1],
            self.records + [dict(id="c")],
            self.records + self.records,
        ):
            with self.subTest(n=len(records)):
                write_jsonl(self.pred, records)
                with self.assertRaises(ValueError):
                    seal(self.loc, self.plan, "ce")
                self.assertFalse((self.loc["N"] / "ce.sealed.json").exists())

    def test_seal_stable_then_reject_changed_caption(self):
        path = self.loc["N"] / "ce.sealed.json"
        self.assertEqual(seal(self.loc, self.plan, "ce"), self.pred)
        first = read(path)
        seal(self.loc, self.plan, "ce")
        self.assertEqual(first, read(path))
        self.records[0]["caption"] = "other"
        write_jsonl(self.pred, self.records)
        with self.assertRaises(ValueError):
            seal(self.loc, self.plan, "ce")
        self.assertEqual(first, read(path))

    def test_reject_changed_freeze_and_manifest(self):
        seal(self.loc, self.plan, "ce")
        (self.loc["N"] / "freeze.json").write_text('{"changed":true}')
        with self.assertRaises(ValueError):
            seal(self.loc, self.plan, "ce")
        (self.loc["N"] / "freeze.json").write_text("{}")
        self.ordered[0]["image"] = "unknown.jpg"
        write_jsonl(self.manifest, self.ordered)
        with self.assertRaises(ValueError):
            seal(self.loc, self.plan, "ce")

    def test_meal_cache_rejects_answers_before_loading(self):
        self.ordered[0]["target"] = {}
        write_jsonl(self.manifest, self.ordered)
        with self.assertRaisesRegex(ValueError, "RGB-only"):
            visual_data(self.manifest, [self.loc["N"]], "test")
