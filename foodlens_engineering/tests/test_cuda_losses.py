"""CUDA regression: strict determinism must preserve token CE and gradients."""
import unittest
import torch
from torch.nn import functional as F
from foodlens.losses import token_loss


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class DeterministicTokenLossTests(unittest.TestCase):
    def test_noncontiguous_logits_match_cpu_loss_and_gradient(self):
        previous = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            cpu = torch.linspace(-2, 2, 154).reshape(2, 11, 7).transpose(1, 2).requires_grad_()
            target = torch.tensor([[4, 5, 2, 0, 0, 0, 0], [8, 4, 9, 2, 0, 0, 0]])
            reference = F.cross_entropy(cpu.transpose(1, 2), target, ignore_index=0,
                                        reduction="sum") / target.ne(0).sum()
            reference.backward()
            gpu = cpu.detach().to("cuda").requires_grad_()
            actual = token_loss(gpu, target.cuda())
            actual.backward()
            torch.testing.assert_close(actual.cpu(), reference, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(gpu.grad.cpu(), cpu.grad, rtol=1e-6, atol=1e-7)
        finally:
            torch.use_deterministic_algorithms(previous)

    def test_all_padding_is_finite_zero_with_zero_gradient(self):
        previous = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            logits = torch.zeros(2, 3, 5, device="cuda", requires_grad=True)
            loss = token_loss(logits, torch.zeros(2, 3, device="cuda", dtype=torch.long))
            loss.backward()
            self.assertEqual(loss.item(), 0.)
            self.assertEqual(logits.grad.count_nonzero().item(), 0)
        finally:
            torch.use_deterministic_algorithms(previous)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class EvalModeSCSTTests(unittest.TestCase):
    def test_eval_gru_policy_keeps_cuda_backward_and_restores_training(self):
        from foodlens.models import CaptionA, ModelConfig
        from foodlens.scst import scst_loss
        from foodlens.text import Vocabulary
        torch.manual_seed(42)
        vocab = Vocabulary(["<PAD>", "<BOS>", "<EOS>", "<UNK>", "rice", "soup"])
        model = CaptionA(len(vocab), ModelConfig(backbone="tiny", hidden=32,
                         embedding=32, feedforward=128, dropout=.1)).cuda().train()
        calls = []
        def reward(ids, texts):
            calls.append(texts)
            return [float(len(calls) == 1)] * len(ids)
        loss, diagnostics = scst_loss(model, torch.ones(2, 3, 32, 32, device="cuda"),
                                     ["a", "b"], reward, vocab=vocab, max_tokens=4)
        loss.backward()
        self.assertTrue(model.training)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(len(diagnostics), 2)
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertTrue(any(g.count_nonzero() for g in gradients))
