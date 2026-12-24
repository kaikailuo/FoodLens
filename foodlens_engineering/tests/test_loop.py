"""Small tests of the validation experiments. No models, network or real data needed."""

import base64
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from foodlens.data import read_jsonl
from foodlens.judge import DIMENSIONS, lock_samples, prepare_candidates
from foodlens.runtime import write_jsonl
from scripts.loop_average import average
from scripts.loop_consensus import lexical_matrix
from scripts.loop_decode import MixedWidth
from scripts.loop_detail import extend
from scripts.loop_flip import combine
from scripts.loop_ingredients import local_loss
from scripts.loop_judge_summary import paired
from scripts.loop_meal import PortionNet
from scripts.loop_negative import rotate
from scripts import loop_openlux as api
from scripts.loop_quantity import training_pairs, QuantityNet
from scripts.loop_records import choose, mix
from scripts.loop_weighted import token_weights


class VisualTraining(unittest.TestCase):
    def test_phrase_vocab_frozen_and_unknown_penalized(self):
        train, stats = lexical_matrix([["a", "b"], ["x"], ["a"]], 1)
        lexical, _ = lexical_matrix([["b"], ["b", "extra"], [], ["extra"]], 1, stats)
        self.assertEqual(train.shape, (3, 3))
        norms = np.linalg.norm(lexical.toarray(), axis=1)
        np.testing.assert_allclose(norms, [1, 2**-0.5, 0, 0], atol=1e-6)
        self.assertNotIn(("extra",), stats[0])

    def test_reverse_horizontal_view(self):
        x = torch.eye(16).unsqueeze(0)
        f = x.reshape(1, 4, 4, 16).flip(2).flatten(1, 2)
        torch.testing.assert_close(combine(x, f, x), x)
        with self.assertRaises(ValueError):
            combine(x, x, x[:, 1:])
        with self.assertRaises(ValueError):
            combine(*[x[:, :4]] * 3)

    def test_train_only_strict_portion_pairs(self):
        def row(g, extra, split="train"):
            items = [dict(name="rice", weight_g=g)]
            if extra:
                items.append(dict(name="egg", weight_g=extra))
            return dict(split=split, target=dict(items=items, total_weight_g=g + extra))

        rows = [row(10, 0), row(10, 8), row(10, 8), row(10, 0), row(9, 17)]
        self.assertEqual(training_pairs(rows), [(0, 1)])
        with self.assertRaises(ValueError):
            training_pairs([*rows, row(9, 0, "val")])

    def test_portions_and_nonnegative_density(self):
        cfg = dict(width=8, dropout=0.1, temperature=2.0)
        prior = torch.tensor([0.0, 0.4, 1.0])
        x = torch.randn(2, 7)
        g = torch.randn(2, 16, 5)
        p = PortionNet(7, 5, prior, cfg).eval()
        y, w, t = p(x, g)
        self.assertEqual((y.shape, w.shape, t.shape), ((2, 3), (2, 3), (2, 6)))
        torch.testing.assert_close(p(x, g.flip(1))[1], w)
        d, r, c = QuantityNet((7, 5), prior, cfg)(x, g)
        self.assertTrue((d > 0).all() and torch.isfinite(c).all())
        self.assertEqual(r.shape, (2, 6))
        val = local_loss(g, torch.randn(2, 16, 3), torch.ones(2, 3))
        self.assertEqual(float(val), 0.0)

    def test_policy_does_not_use_true_count(self):
        items, t = choose(
            ["rice", "meat", "nuts"], [0.5, 0.1, 0.05], [30, 10, 2], [2], 3, [], minimum=0.75
        )
        self.assertEqual(set(items), {"rice", "meat"})
        self.assertEqual(t, [2])
        self.assertTrue(0 < items["meat"] < 10)
        with self.assertRaises(ValueError):
            mix([{}, {}], [1.0, 1.0])
        self.assertEqual(mix([{}, {"count": np.array([4])}], [0.2, 0.8])["count"][0], 4)

    def test_mixed_width_averages_probabilities(self):
        class Decoder(nn.Module):
            def __init__(self, n):
                super().__init__()
                self.cfg = {"width": n, "max_tokens": 8}

            def forward(self, ids, x, last=False):
                if x.size(-1) != self.cfg["width"] or not last:
                    raise AssertionError()
                return x[:, :2]

        model = MixedWidth([Decoder(3), Decoder(4)])
        mem = torch.tensor([[2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0]])
        torch.testing.assert_close(model(None, mem, last=True).exp(), torch.tensor([[0.5, 0.5]]))

    def test_averaging_rejects_reordered_snapshots(self):
        with TemporaryDirectory() as t:
            paths = [Path(t) / f"{j}.pt" for j in (1, 2)]
            for epoch, p in enumerate(paths, 1):
                torch.save(
                    dict(
                        epoch=epoch,
                        config={},
                        dimensions=(8, 8),
                        train_ids=["a"],
                        vocab=["b"],
                        names=torch.tensor([1]),
                        lookup={},
                        model={"a": torch.tensor([2.0 * epoch])},
                    ),
                    p,
                )
            dest = Path(t) / "avg.pt"
            with self.assertRaises(ValueError):
                average(paths[::-1], dest)
            average(paths, dest)
            self.assertEqual(float(torch.load(dest, weights_only=True)["model"]["a"]), 3.0)
            with self.assertRaises(FileExistsError):
                average(paths, dest)

    def test_weighting_document_not_token_frequency(self):
        v = token_weights(torch.tensor([[4, 4, 4], [5, 5, 5], [4, 5, 0]]), 7)
        self.assertEqual(v[4], v[5])
        self.assertTrue(torch.equal(v[:4], torch.ones(4)))


class JudgeChecks(unittest.TestCase):
    def test_fixed_derangement(self):
        ids = ["e", "b", "c", "d", "a"]
        d = rotate(ids)
        self.assertEqual(d, rotate(ids[::-1]))
        self.assertEqual(set(d.values()), set(ids))
        self.assertFalse(any(k == v for k, v in d.items()))
        for bad in (["x"], ["a", "b", "a"]):
            with self.assertRaises(ValueError):
                rotate(bad)

    def test_control_does_not_change_base_caption(self):
        self.assertEqual(extend("a bowl", "New."), "a bowl. New.")
        self.assertEqual(extend("A bowl.", "New."), "A bowl. New.")
        with self.assertRaises(ValueError):
            extend("a Kiwi", "New.")
        scores = paired(np.ones((6, 4)), np.full((6, 4), 2.0))
        for d in DIMENSIONS:
            self.assertEqual(scores[d]["win"], 6)
            self.assertEqual(scores[d]["interval"], [1.0, 1.0])

    def test_budget_and_redirect(self):
        self.assertIsNone(api.NoRedirect().redirect_request())
        self.assertLessEqual(240 * api.RESERVE, 1.50)
        q = [{"sample_id": i} for i in range(241)]
        self.assertEqual(api.chargeable(q[:2], q[:1]), q[1:2])
        for rows, ledger in ((q, []), (q[:2], q[:1] * 2), (q[:1], q[1:2])):
            with self.assertRaises(ValueError):
                api.chargeable(rows, ledger)
        with self.assertRaises(ValueError):
            api.fetch("https://example.invalid/")
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(api.credential())

    def test_price_and_image_limits(self):
        obj = dict(
            group_ratio={"a": 1.0, "b": 2.0},
            data=[
                dict(
                    model_name=api.MODEL,
                    quota_type=0,
                    model_ratio=0.2,
                    enable_groups=["a", "b"],
                    completion_ratio=4,
                )
            ],
        )
        self.assertAlmostEqual(api.check_rates(obj)["catalog_max_input_per_m"], 0.8)
        obj["group_ratio"]["b"] = 3.0
        with self.assertRaises(ValueError):
            api.check_rates(obj)
        im = Image.new("RGB", (1440, 800))
        body = api.request_body(im, "rice")
        raw = body["messages"][0]["content"][0]["image_url"]["url"].split(",")[1]
        with Image.open(io.BytesIO(base64.b64decode(raw))) as jpeg:
            self.assertEqual(max(jpeg.size), 640)
        with self.assertRaises(ValueError):
            api.request_body(im, "a" * 5000)

    def test_blind_manifest_and_reject_tampering(self):
        with TemporaryDirectory() as name:
            d = Path(name)
            pop, locked, pred, blind = d / "pop", d / "lock", d / "pred", d / "blind"
            write_jsonl(pop, (dict(id=str(i), image=f"{i}.jpg") for i in range(60)))
            lock_samples(pop, locked)
            write_jsonl(pred, (dict(id=str(i), caption="rice") for i in range(60)))
            prepare_candidates(locked, [pred], blind)
            queue = blind / "candidates.jsonl"
            self.assertEqual(len(api.check_queue(locked, queue)), 60)
            queue.write_bytes(queue.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                api.check_queue(locked, queue)

    def test_mock_send_resume_and_interrupt(self):
        with TemporaryDirectory() as name:
            d = Path(name)
            Image.new("RGB", (12, 12)).save(d / "pic.jpg")
            queue = d / "q"
            queue.write_text("mock")
            row = dict(sample_id="s", candidate_id="a", image_id="i", image="pic.jpg", caption="rice")
            args = SimpleNamespace(out=d / "run", locked=d / "l", candidates=queue, data=d, send=True)
            response = dict(
                model=api.MODEL,
                usage=dict(prompt_tokens=60, completion_tokens=40),
                choices=[
                    dict(
                        finish_reason="stop",
                        message=dict(
                            content=json.dumps(
                                {k: dict(score=4, evidence="visible") for k in DIMENSIONS}
                            )
                        ),
                    )
                ],
            )
            calls = []

            def mock(url, key=None, body=None):
                calls.append(url)
                if url == "/v1/models":
                    return {"data": [{"id": api.MODEL}]}
                if url == "/api/pricing":
                    return {}
                return response

            with (
                patch.object(api, "check_queue", return_value=[row]),
                patch.object(api, "credential", return_value="mock-only-value"),
                patch.object(api, "fetch", side_effect=mock),
                patch.object(api, "check_rates", return_value={}),
            ):
                api.run(args)
                api.run(args)
                self.assertEqual(calls.count("/v1/chat/completions"), 1)
                self.assertEqual(read_jsonl(args.out / "scores.jsonl")[0]["status"], "ok")
                self.assertFalse(any(b"mock-only-value" in f.read_bytes() for f in args.out.iterdir()))
                (args.out / "scores.jsonl").write_text("")
                with self.assertRaises(RuntimeError):
                    api.run(args)
                self.assertEqual(calls.count("/v1/chat/completions"), 1)


class PanelChecks(unittest.TestCase):
    def test_retry_ledger_keeps_failed_reservation_and_scopes_blind_aliases(self):
        from scripts import loop_panel as panel

        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / "panel"
            folder.mkdir()
            rows = {(k, "s"): dict(sample_id="s", candidate_id="a", image_id="i") for k in panel.PARTS}
            events = [
                dict(attempt=i, arm=k, sample_id="s") for i, k in enumerate(("pair", "negative", "pair"))
            ]
            score = dict(
                **rows[("pair", "s")],
                status="ok",
                scores={dim: dict(score=4, evidence="observed") for dim in DIMENSIONS},
                details=dict(model=api.MODEL, prompt_tokens=500, completion_tokens=150),
            )
            write_jsonl(folder / "attempts.jsonl", events)
            write_jsonl(
                folder / "results.jsonl",
                [
                    dict(**events[2], record=score),
                    dict(**events[0], record=dict(status="backend_failed")),
                ],
            )
            counts, valid, charged, events_count = panel.audit(root, folder, rows)
            self.assertEqual(set(valid), {("pair", "s")})
            self.assertEqual(counts[("pair", "s")], 2)
            self.assertEqual(events_count, 3)
            self.assertAlmostEqual(charged, 2 * api.RESERVE + 0.0011)
            api.append(folder / "results.jsonl", dict(**events[2], record=score))
            with self.assertRaises(ValueError):
                panel.audit(root, folder, rows)

    def test_panel_recovery_reuses_first_accepted_result(self):
        from scripts import loop_panel as panel
        from threading import Lock

        with TemporaryDirectory() as temp:
            root = Path(temp)
            Image.new("RGB", (12, 12)).save(root / "pic.jpg")
            (root / "evidence").mkdir()
            for arm in panel.PARTS:
                blind = root / ("judge-" + arm) / "blind"
                blind.mkdir(parents=True)
                (blind / "candidates.jsonl").write_text("mock")
            rows = {
                (k, str(i)): dict(
                    sample_id=str(i), candidate_id="a", image_id=str(i), image="pic.jpg", caption="rice"
                )
                for k in panel.PARTS
                for i in range(3)
            }
            response = dict(
                model=api.MODEL,
                usage=dict(prompt_tokens=80, completion_tokens=160),
                choices=[
                    dict(
                        finish_reason="stop",
                        message=dict(
                            content=json.dumps(
                                {k: dict(score=3, evidence="visible") for k in DIMENSIONS}
                            )
                        ),
                    )
                ],
            )
            lock = Lock()
            attempts = []

            def mock(path, key=None, body=None):
                if path == "/v1/models":
                    return {"data": [{"id": api.MODEL}]}
                if path == "/api/pricing":
                    return {}
                with lock:
                    attempts.append(1)
                    if len(attempts) == 2:
                        raise RuntimeError("OpenLux TimeoutError")
                return response

            rates = {"catalog_max_input_per_m": 0.3, "catalog_max_output_per_m": 1.2}
            with (
                patch.object(panel, "preflight", return_value=rows),
                patch.object(api, "credential", return_value="mock-only-value"),
                patch.object(api, "fetch", side_effect=mock),
                patch.object(api, "check_rates", return_value=rates),
                patch.object(panel, "summarize", return_value={}),
                patch("builtins.print"),
            ):
                panel.complete(root, root, True)
                panel.complete(root, root, True)
            self.assertEqual(len(attempts), 7)
            usage = json.loads((root / "panel/usage.json").read_text())
            self.assertEqual(usage["valid"], 6)
            self.assertEqual(usage["unsuccessful_or_interrupted"], 1)
            self.assertLess(usage["local_reservation_usd"], api.BUDGET)
            self.assertNotIn(
                "mock-only-value", "".join(f.read_text() for f in (root / "panel").glob("*.json*"))
            )


class OrdinalAgreement(unittest.TestCase):
    def test_known_and_degenerate_pairs(self):
        from scripts.loop_agreement import ordinal

        x = ordinal([1, 2, 3], [1, 2, 3])
        self.assertAlmostEqual(x["quadratic_kappa"], 1)
        self.assertEqual(ordinal([1, 1], [1, 1])["spearman"], None)
        self.assertEqual(ordinal([1, 1], [1, 1])["quadratic_kappa"], None)
        self.assertEqual(ordinal([1, 5], [5, 1])["quadratic_kappa"], -1)
        with self.assertRaises(ValueError):
            ordinal([1], [0])
