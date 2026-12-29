"""Portable checks for cost accounting and the independent RGB inference path."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

from scripts.loop_views import PlateViews
from scripts.rgb_features import Views
from scripts.supp_inventory import systems
from scripts.supp_rgb_bench import compare_rows, crops, standardized


class SupplementInventoryTests(unittest.TestCase):
    def test_shared_encoders_and_totals(self):
        groups, models = {}, {}
        for group in ["V1", "V2", "V3", "V4", "Q"]:
            groups[group] = []
            for seed in ([2026, 123, 777] if group == "Q" else [42, 123, 777]):
                key = f"{group}_{seed}"
                groups[group].append(key)
                kinds = ["siglip2"]
                if seed != 123:
                    kinds.append("dinov2")
                    if group == "V1":
                        kinds.append("clip")
                models[key] = dict(kinds=kinds, views=4 if group == "V4" else 2)
        for key in ("siglip2", "dinov2", "clip", "Qwen", "L0", "L1", "Hybrid"):
            models[key] = {}
        for model in models.values():
            model.update(parameters=1, task_trainable=1, vision_only_parameters=1)
        rows = systems(SimpleNamespace(head_groups=groups, models=models))
        self.assertEqual([s["heads"] for s in rows], [15, 15, 12, 6, 2, 2, 2])
        self.assertEqual([s["encoder_views_min"] for s in rows], [10, 10, 10, 8, 8, 4, 8])
        self.assertEqual([s["head_views"] for s in rows], [36, 36, 30, 18, 6, 6, 6])
        self.assertEqual(rows[0]["full_parameters"] - rows[1]["full_parameters"], 4)
        self.assertEqual(rows[4]["dependencies"][:2], ["V4_42", "Q_2026"])
        self.assertIn("clip", rows[2]["dependencies"])
        self.assertNotIn("clip", rows[3]["dependencies"])

    def test_rgb_views_equal_archived_transforms(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pixels = np.random.default_rng(5).integers(0, 256, (101, 157, 3), dtype=np.uint8)
            image = root / "frame.png"
            Image.fromarray(pixels).save(image)
            m = root / "input.jsonl"
            m.write_text(json.dumps(dict(id="a", image="frame.png")) + "\n")
            for side, resample in [(384, 3), (448, 2)]:
                expected = torch.cat([ds(m, root, "nutrition", side, resample)[0]
                                      for ds in [Views, PlateViews]])
                actual = np.stack([np.asarray(v.resize((side, side), resample)) for v in crops(image)])
                np.testing.assert_array_equal(expected.numpy(), actual)

    def test_quantity_uses_only_first_two_views(self):
        data = {"siglip2": [torch.arange(8).view(1, 4, 2), torch.zeros(1, 4, 2, 2)]}
        stats = [(torch.zeros(2), torch.ones(2))] * 2
        state = dict(kinds=["siglip2"], stats=stats, feature_stats=stats)
        qty = standardized(data, state, True)
        port = standardized(data, state, False)
        self.assertEqual(qty[0].shape, (1, 2, 2))
        self.assertTrue(torch.equal(qty[0], port[0][:, :2]))
        self.assertEqual(qty[1].shape, (1, 2, 2, 2))
        self.assertEqual(port[1].shape, (1, 4, 2, 2))

    def test_missing_replay_treated_as_error(self):
        with self.assertRaises(ValueError):
            compare_rows([], [])


if __name__ == "__main__":
    unittest.main()
