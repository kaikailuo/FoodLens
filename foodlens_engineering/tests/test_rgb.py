import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from foodlens.rgb import calibrate, kernel_ridge, micro_threshold, stratified_indices
from foodlens.schema import TOTAL_FIELDS, validate_record
from foodlens.vit_caption import DecoderEnsemble, ViTCaptioner, beam_search
from scripts.ensemble import sha
from scripts.rgb_caption import openings
from scripts.rgb_compare import samples
from scripts.rgb_portions import MealHead, fit_predict
from scripts.rgb_restore import apply_head
from scripts.rgb_probe import train_rows
from scripts.rgb_features import Views
from scripts.rgb_nutrition import records, support, targets
from scripts.rgb_text import contains
from scripts.vit_scst import advantages, policy


class VisualRegressionTests(unittest.TestCase):
    def test_block_press_matches_refitting_with_intercept(self):
        torch.manual_seed(123)
        x, z = torch.randn(13, 6, dtype=torch.double), torch.randn(4, 6, dtype=torch.double)
        y = torch.randn(13, 3, dtype=torch.double) + 4
        g, c = x @ x.T, z @ x.T

        def fit(t, q):
            a, b = x[t], y[t]
            d = a - a.mean(0)
            w = torch.linalg.solve(d.T @ d + .3*torch.eye(6, dtype=d.dtype), d.T @ (b-b.mean(0)))
            return ((q-a.mean(0)) @ w + b.mean(0)).float()

        for folds in (None, 4):
            pred, val = kernel_ridge(g, c, y, .3, folds)
            torch.testing.assert_close(val, fit(slice(None), z))
            n = folds or len(y)
            for j in range(n):
                hold = slice(j*len(y)//n, (j+1)*len(y)//n)
                keep = torch.ones(len(y), dtype=torch.bool)
                keep[hold] = False
                torch.testing.assert_close(pred[hold], fit(keep, x[hold]))
        with self.assertRaises(ValueError):
            kernel_ridge(g, c, y, .3, 1)

    def test_calibration_uses_nonnegative_weights(self):
        fit, hold = stratified_indices([0, 1]*6+[2])
        self.assertEqual(hold, [8, 9])
        self.assertIn(12, fit)
        y = torch.tensor([0, 1])
        positive = torch.eye(2)
        coefficients = calibrate([positive, -positive], y)
        self.assertGreater(float(coefficients[0]), float(coefficients[1]))
        self.assertGreaterEqual(float(coefficients.min()), 0.)
        threshold, f1 = micro_threshold(positive, positive)
        self.assertGreater(threshold, 0)
        self.assertEqual(f1, 1.)

    def test_train_only_materialization_and_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder/"training").mkdir()
            labels = folder/"training"/"caption.jsonl"
            labels.write_text(json.dumps(dict(id="train1", category="Soup", split="train", caption="Soup."))+"\n")
            (folder/"input_hashes.json").write_text(json.dumps({"caption_train": sha(labels)}))
            args = SimpleNamespace(rgb=folder)
            self.assertEqual(train_rows(args, "caption", ["train1"])[0]["category"], "Soup")
            with self.assertRaises(ValueError):
                train_rows(args, "caption", ["validation1"])
            labels.write_text("{}")
            with self.assertRaises(ValueError):
                train_rows(args, "caption", ["train1"])

    def test_patch_head_is_invariant_to_spatial_permutations_at_eval(self):
        cfg = {"width": 16, "dropout": .3}
        head = MealHead(10, 8, 3, cfg, torch.full((3,), .25)).eval()
        global_features, patches = torch.randn(2, 10), torch.randn(2, 16, 8)
        before = head(global_features, patches)
        after = head(global_features, patches.flip(1))
        self.assertEqual([tuple(a.shape) for a in before], [(2, 3), (2, 3), (2, 5)])
        for a, b in zip(before, after):
            torch.testing.assert_close(a, b)

    def test_saved_head_replays_without_labels(self):
        cfg = dict(width=16, dropout=.1, lr=.001, weight_decay=.01, epochs=1, batch=4)
        kinds = ["tiny"]
        blocks = {("tiny", name): [torch.randn(n, 2, *dims) for n in (12, 5)]
                  for name, dims in (("global", (6,)), ("grid", (16, 8)))}
        y = torch.rand(12, 11)
        y[:, :3] = torch.eye(3).repeat(4, 1)
        y[:, 3:6] *= y[:, :3]
        with tempfile.TemporaryDirectory() as folder:
            original = fit_predict(blocks, kinds, y, list("abc"), cfg, 42, Path(folder))
            state = torch.load(Path(folder)/"seed-42.pt", map_location="cpu", weights_only=True)
            query = {"tiny": {k: blocks["tiny", k][1] for k in ("grid", "global")}}
            replay = apply_head(state, query, "cpu")
            for a, b in zip(original[:3], replay, strict=True):
                torch.testing.assert_close(a, b)

    def test_paired_bootstrap_preserves_denominator(self):
        for block in (1, 10):
            weights = next(samples(27, block, repeat=8))
            self.assertEqual(tuple(weights.shape), (8, 27))
            self.assertTrue((weights.sum(1) == 27).all())

    def test_rgb_only_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"x.jsonl"
            for text in ([{"id": "a", "image": "x", "target": {}}],
                         [{"id": "a", "image": "x"}]*2):
                path.write_text("".join(json.dumps(x)+"\n" for x in text))
                with self.assertRaises(ValueError):
                    Views(path, Path(d), "nutrition", 224, 3)

    def test_canonical_targets_and_failure_retention(self):
        row = {"items": [{"name": "Carrot", "weight_g": 6.}, {"name": "carrot ", "weight_g": 9.}],
               **dict.fromkeys(TOTAL_FIELDS, 10.)}
        names, y = targets([{"target": row}], "cpu")
        self.assertEqual(names, ["carrot"])
        self.assertEqual(y[0, :2].tolist(), [1., 15.])
        bad = [{"raw": "{"}, {"record": row, "truncated": True}, {"status": "inference_failed"}]
        self.assertEqual(dict(support(bad)), {})
        self.assertEqual(support(bad+[{"record": row}])["carrot"], [15.])
        for inputs in (bad, bad+[{"record": row}]):
            outputs = dict(records(names, [.85], [14.], [12.]*5, .3, inputs, 1.))
            self.assertIn("replace", outputs)
            self.assertTrue(all(not validate_record(v) for v in outputs.values()))


class VisualDecoderTests(unittest.TestCase):
    def test_prefix_ignores_nontraining_rows_and_unknowns(self):
        rows = [{"split": "train", "caption": "A bowl of pea soup with herbs.", "category": "Pea_soup"},
                {"split": "val", "caption": "White rice", "category": "White_rice"}]
        index = {t: j+4 for j, t in enumerate("a bowl of pea soup white rice".split())}
        self.assertEqual(openings(rows, index), {"Pea_soup": [4, 5, 6, 7, 8]})
        self.assertEqual(openings(rows, {}), {})
        self.assertTrue(contains("A plate of red curry.", "Red_curry"))
        self.assertFalse(contains("red curries", "Red_curry"))

    def test_causality_and_ensemble_beam(self):
        cfg = dict(width=16, heads=2, dropout=0., category_dropout=0., layers=1, max_tokens=6)
        m = ViTCaptioner(cfg, 20, torch.tensor([[0, 0], [5, 6]]), 8, 12).eval()
        context = m.memory(torch.randn(2, 16, 8), torch.randn(2, 12), torch.tensor([1, 0]))
        a = torch.tensor([[1, 5, 6], [1, 7, 8]])
        b = a.clone()
        b[:, 2] = 9
        torch.testing.assert_close(m(a, context)[:, :2], m(b, context)[:, :2])
        ens = DecoderEnsemble([m, m]).eval()
        pair = torch.stack([context, context], 1)
        torch.testing.assert_close(ens(a, pair, last=True).exp(), m(a, context, last=True).softmax(-1))
        beams, scores = beam_search(ens, pair, 3)
        self.assertTrue(torch.isfinite(scores).all())
        self.assertTrue((scores[:, 0] >= scores[:, 1]).all())
        self.assertTrue(beams[:, :, 0].eq(1).all())
        for seq in beams.flatten(0, 1).tolist():
            if 2 in seq:
                self.assertTrue(all(t == 0 for t in seq[seq.index(2)+1:]))

    def test_rl_masks_and_leave_one_out_baseline(self):
        rewards = torch.tensor([[1.], [3.], [5.]])
        torch.testing.assert_close(advantages(rewards), torch.tensor([[0.], [3.]]))
        torch.testing.assert_close(advantages(rewards[:2]), torch.tensor([[2.]]))
        scores = policy(torch.zeros(4, 9)).softmax(-1)
        self.assertTrue(scores[:, [0, 1, 3]].eq(0).all())
        self.assertTrue(scores[:, 2].gt(0).all())


if __name__ == "__main__":
    unittest.main()
