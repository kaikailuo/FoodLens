import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import torch

from foodlens.caption_metrics import build_df_cache
from foodlens.data import sha256
from foodlens.models import CaptionB
from foodlens.scst import leave_one_out_baselines, policy_loss, scst_loss
from foodlens.text import Vocabulary
from foodlens.training import TrainConfig, load_train_config, resume_compatible_config, run_training
from scripts.calibrate_multisample import matched_weight
from test_engineering import ART, fixtures, tiny


class MultisampleTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
    def test_standalone_bf16_scst_has_all_caption_gradients(self):
        vocab = Vocabulary(["<PAD>", "<BOS>", "<EOS>", "<UNK>", "rice", "soup"])
        model = CaptionB(len(vocab), tiny()).cuda().train()
        images = torch.randn(2, 3, 16, 16, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = scst_loss(model, images, ["a", "b"], lambda ids, texts: [float(len(ids))] * len(ids),
                                vocab=vocab, samples_per_image=4, max_tokens=6)
        loss.backward()
        for name, p in model.named_parameters():
            if not name.startswith("visual."):
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertGreater(model.output.weight.grad.norm().item(), 0.)

    def test_leave_one_out_signs_grouping_and_average(self):
        rewards = torch.tensor([[1., 2., 3., 6.], [8., 8., 8., 8.]], requires_grad=True)
        base = leave_one_out_baselines(rewards)
        torch.testing.assert_close(base, torch.tensor([[11/3, 10/3, 3., 2.], [8.] * 4]))
        tokens = torch.tensor([[4, 2, 0]] * 8)
        logp = torch.zeros(8, 3, requires_grad=True)
        policy_loss(logp, tokens, rewards.flatten(), base.flatten()).backward()
        expected = torch.tensor([1/3, 1/6, 0., -.5, 0., 0., 0., 0.])
        torch.testing.assert_close(logp.grad[:, 0], expected)
        torch.testing.assert_close(logp.grad[:, 1], expected)
        self.assertFalse(logp.grad[:, 2].any())
        self.assertIsNone(rewards.grad)
        with self.assertRaises(ValueError):
            leave_one_out_baselines(torch.ones(2, 1))

    def test_same_samples_and_distinct_baselines(self):
        torch.manual_seed(51)
        vocab = Vocabulary(["<PAD>", "<BOS>", "<EOS>", "<UNK>", "rice", "soup"])
        model = CaptionB(len(vocab), tiny()).train()
        images = torch.randn(2, 3, 16, 16)
        samples = []
        for method in ("scst", "rloo"):
            calls = []
            def reward(ids, texts):
                calls.append(list(ids))
                return [1., 2., 3., 6., 8., 8., 8., 8.] if len(ids) == 8 else [5., 2.]

            torch.manual_seed(42)
            model.zero_grad(set_to_none=True)
            loss, rows = scst_loss(model, images, ["a", "b"], reward, vocab=vocab, method=method,
                                   samples_per_image=4, max_tokens=8)
            loss.backward()
            self.assertTrue(model.training)
            self.assertTrue(torch.isfinite(model.output.weight.grad).all())
            self.assertGreater(model.output.weight.grad.norm().item(), 0.)
            self.assertEqual(calls[0], ["a"] * 4 + ["b"] * 4)
            self.assertEqual([r["sample_index"] for r in rows], list(range(4)) * 2)
            samples.append([r["sample"] for r in rows])
            if method == "rloo":
                self.assertEqual(len(calls), 1)
                self.assertTrue(all(r["greedy"] is None for r in rows))
                self.assertAlmostEqual(sum(r["advantage"] for r in rows[:4]), 0., places=5)
                self.assertEqual(rows[3]["baseline_reward"], 2.)
            else:
                self.assertEqual(calls[1], ["a", "b"])
                self.assertEqual([r["baseline_reward"] for r in rows], [5.] * 4 + [2.] * 4)
        self.assertEqual(*samples)

    def test_configs_and_resume_guard(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        base = load_train_config(root / "train_paired_b_scst.json")
        legacy = asdict(base)
        del legacy["samples_per_image"]
        self.assertEqual(resume_compatible_config(legacy), resume_compatible_config(asdict(base)))
        for method in ("scst", "rloo"):
            config = load_train_config(root / f"train_paired_b_{method}4.json")
            self.assertEqual(config, replace(base, method=method, samples_per_image=4))
            self.assertNotEqual(resume_compatible_config(asdict(config)), resume_compatible_config(legacy))
        for method, k in [("ce", 2), ("rloo", 1), ("scst", 0), ("scst", True), ("rloo", 1.5)]:
            with self.assertRaises(ValueError):
                replace(base, method=method, samples_per_image=k)
        self.assertAlmostEqual(matched_weight(.5, 9.5), .05)
        with self.assertRaises(ValueError):
            matched_weight(.5, 0.)

    def test_real_cider_training_and_resume(self):
        with tempfile.TemporaryDirectory(dir=ART) as directory:
            root = Path(directory)
            rows, _ = fixtures(root)
            manifest = root / "caption.jsonl"
            build_df_cache(rows[:4], root / "df.json", manifest_sha256=sha256(manifest))
            config = TrainConfig(family="B", model=asdict(tiny()), engineering=True, monitor="val_loss",
                                 metrics=[], epochs=1, batch_size=2, max_tokens=6, updates_per_epoch=1)
            run_training(config, data_root=root, out=root/"b", manifest=manifest)
            for method in ("scst", "rloo"):
                c = replace(config, method=method, paired_sampling=True, samples_per_image=4)
                kwargs = dict(data_root=root, out=root/method, manifest=manifest, df_cache=root/"df.json")
                run_training(c, initialize=root/"b/best.pt", **kwargs)
                row = json.loads((root/method/"train.jsonl").read_text())
                self.assertEqual(len(row["rewards"]), 8)
                self.assertEqual(len((root/method/"predictions-1.jsonl").read_text().splitlines()), 2)
                with self.assertRaisesRegex(ValueError, "resume configuration differs"):
                    run_training(replace(c, samples_per_image=2), resume=root/method/"last.pt", **kwargs)
                state = run_training(replace(c, epochs=2), resume=root/method/"last.pt", **kwargs)
                self.assertEqual(state["step"], 2)
