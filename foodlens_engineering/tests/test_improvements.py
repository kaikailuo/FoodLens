import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import torch

from foodlens.caption_metrics import build_df_cache
from foodlens.data import sha256
from foodlens.ensemble import fuse_records, rank_caption, repeated_trigram
from foodlens.judge import DIMENSIONS, stable_id
from foodlens.judge_stats import analyze_judge
from foodlens.models import CaptionA, CaptionB, ModelConfig, VisualEncoder
from foodlens.runtime import write_jsonl
from foodlens.training import TrainConfig, restore_model, run_training, load_train_config
from test_engineering import ART, fixtures, record, tiny


class EnsembleTests(unittest.TestCase):
    def test_rank_and_failure(self):
        rows = [{"caption": "rice with beans rice with beans"}, {"caption": "rice and beans"}]
        self.assertTrue(repeated_trigram(rows[0]["caption"]))
        self.assertEqual(rank_caption(rows, [.70, .69])["source_index"], 1)
        self.assertEqual(rank_caption(rows, [.80, .69])["source_index"], 0)
        self.assertEqual(rank_caption([{}], [0])["status"], "inference_failed")
        with self.assertRaises(ValueError):
            rank_caption(rows, [1])

    def test_fuse_one_vote_per_source_and_full_denominator(self):
        a, b = record(10.), record(20.)
        a["items"] += [dict(name=" brown  rice ", weight_g=4), dict(name="jam", weight_g=3)]
        out = fuse_records([{"raw": json.dumps(a)}, {"record": b}, {"raw": "bad"}])
        self.assertEqual(out["valid_sources"], 2)
        self.assertEqual(out["record"]["total_weight_g"], 15)
        self.assertEqual(out["record"]["items"], [{"name": "brown rice", "weight_g": 17}])
        self.assertEqual(fuse_records([{}, {}])["status"], "inference_failed")
        self.assertFalse(fuse_records([{"record": a}, {"record": record()}])["disagreement_empty"])

    def test_judge_without_human_ratings(self):
        rows, scores, metrics = [], [], []
        for i in range(3):
            ids = dict(image_id=str(i), sample_id=stable_id(str(i), "x"))
            rows.append(dict(**ids, candidate_id="x", image="x", caption="x", status="ready"))
            scores.append(dict(**ids, status="ok", scores={
                k: {"score": i + 1, "evidence": "unit test"} for k in DIMENSIONS}))
            metrics.append(dict(**ids, scores={"CIDEr-D": i / 10}))
        result = analyze_judge(rows, scores, [], raters=[], traditional=metrics, repeats=5)
        self.assertEqual(result["two_human_coverage"], 0.)
        self.assertEqual(result["dimensions"][DIMENSIONS[0]]["traditional"]["CIDEr-D"]["judge_spearman"]["estimate"], 1.)
        with self.assertRaises(ValueError):
            analyze_judge(rows, scores, [], raters=[])


class TrainingTests(unittest.TestCase):
    def test_auxiliary_gradient_and_inference(self):
        for cls in (CaptionA, CaptionB):
            model = cls(9, replace(tiny(), category_count=2, frozen_backbone=False)).eval()
            images, inputs = torch.randn(2, 3, 16, 16), torch.ones(2, 3, dtype=torch.long)
            logits, aux = model(images, inputs, with_categories=True)
            torch.testing.assert_close(logits, model(images, inputs))
            torch.nn.functional.cross_entropy(aux, torch.tensor([0, 1])).backward()
            self.assertGreater(model.visual.features[0].weight.grad.abs().sum().item(), 0.)

    def test_visual_and_paired_training(self):
        with tempfile.TemporaryDirectory(dir=ART) as directory:
            root = Path(directory)
            rows, _ = fixtures(root)
            for i, r in enumerate(rows):
                if r["split"] == "train":
                    r["category"] = str(i % 2)
            manifest = root / "caption.jsonl"
            write_jsonl(manifest, rows)
            build_df_cache(rows[:4], root / "df.json", manifest_sha256=sha256(manifest))
            config = TrainConfig(family="B", model=asdict(replace(tiny(), category_count=2)),
                                 category_loss_weight=.2, engineering=True, monitor="val_loss",
                                 metrics=[], epochs=1, batch_size=2, max_tokens=6, updates_per_epoch=1)
            run_training(config, data_root=root, out=root/"b", manifest=manifest)
            self.assertEqual(json.loads((root/"b/best_validation.json").read_text())["epoch"], 1)
            self.assertEqual(len((root/"b/best_validation_predictions.jsonl").read_text().splitlines()), 2)
            for method in ("ce_continue", "scst"):
                paired = replace(config, method=method, paired_sampling=True, category_loss_weight=0.)
                state = run_training(paired, data_root=root, out=root/method, manifest=manifest,
                                     initialize=root/"b/best.pt", df_cache=root/"df.json" if method=="scst" else None)
                self.assertEqual(state["step"], 1)
            hybrid = replace(config, family="hybrid", task="hybrid", category_loss_weight=0.,
                             model=asdict(replace(tiny(), ingredient_prior=True)), total_mse_fraction=.35)
            run_training(hybrid, data_root=root, out=root/"h", train_annotations=root/"train.jsonl",
                         val_annotations=root/"val.jsonl", initialize=root/"b/best.pt")
            model, _, _ = restore_model(root/"h/best.pt")
            self.assertIsNotNone(model.presence)
            log = json.loads((root/"h/train.jsonl").read_text())
            self.assertGreater(log["loss_parts_batch_mean"]["presence"], 0.)

    def test_presets_and_layer4(self):
        root = Path(__file__).resolve().parents[1]/"configs"
        for name in ("caption_a_visual", "caption_b_visual", "hybrid_visual",
                     "paired_b_ce_continue", "paired_b_scst"):
            load_train_config(root/f"train_{name}.json")
        visual = VisualEncoder(ModelConfig())
        visual.unfreeze_layer4()
        visual.train()
        self.assertFalse(visual.features.training)
        self.assertTrue(all(p.requires_grad for p in visual.features[-1].parameters()))
        self.assertFalse(any(p.requires_grad for p in visual.features[:-1].parameters()))


class ProtocolTests(unittest.TestCase):
    def test_adaptive_consensus_and_single_survivor(self):
        sources = []
        for labels in [["a", "b", "c"], ["a", "b"], ["a", "c"], ["a"], ["a"]]:
            r = record(99.2)
            r["items"] = [{"name": n, "weight_g": 20 if n == "b" else 10} for n in labels]
            sources.append({"record": r})
        row = fuse_records(sources)
        self.assertEqual([x["name"] for x in row["record"]["items"]], ["a", "b"])
        self.assertEqual(row["record"]["total_weight_g"], 99.)
        self.assertEqual(len(fuse_records([{}, sources[0]])["record"]["items"]), 3)
        self.assertEqual(fuse_records(sources, votes=3)["record"]["items"], [{"name":"a","weight_g":10}])

    def test_validation_only_plans(self):
        from scripts.validate_improvements import plan
        for stage in ("nutrition", "visual", "judge", "paired", "caption"):
            paths = [Path(x) for x in ("data", "archive", "out", "clip", "visual")]
            for cmd in plan(stage, *paths):
                self.assertNotIn("test", cmd)
                self.assertFalse(any("test.jsonl" in arg for arg in cmd))

    def test_original_checkpoint_compatibility(self):
        from foodlens.training import build_model, resume_compatible_config
        cfg = asdict(tiny())
        cfg.pop("category_count")
        cfg.pop("ingredient_prior")
        for family in ("A", "B", "hybrid"):
            model = build_model(family, 8, cfg, loading=True)
            self.assertFalse(any("category_head" in k or "presence" in k for k in model.state_dict()))
        new = asdict(TrainConfig(engineering=True))
        old = {k: v for k, v in new.items() if k not in ("total_mse_fraction", "category_loss_weight", "paired_sampling")}
        self.assertEqual(resume_compatible_config(old), resume_compatible_config(new))
