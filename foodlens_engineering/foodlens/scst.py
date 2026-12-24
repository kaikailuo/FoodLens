"""Differentiable categorical generation and self-critical policy gradient."""
import torch
from .text import detokenize


def eos_mask(tokens, eos=2, pad=0):
    previous_eos = tokens.eq(eos).cumsum(1) - tokens.eq(eos).long()
    return previous_eos.eq(0) & tokens.ne(pad)


def policy_loss(log_probabilities, tokens, sampled_rewards, baseline_rewards):
    if log_probabilities.shape != tokens.shape:
        raise ValueError("sequence log-probability shape mismatch")
    advantage = (sampled_rewards - baseline_rewards).detach()
    return -(advantage * (log_probabilities * eos_mask(tokens)).sum(1)).mean()


def generate_policy(model, images, *, max_tokens, sample, gru_cache_enabled=False):
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if type(gru_cache_enabled) is not bool:
        raise ValueError("gru_cache_enabled must be boolean")
    prefix = torch.ones(len(images), 1, device=images.device, dtype=torch.long)
    finished = torch.zeros(len(images), device=images.device, dtype=torch.bool)
    memory = model.memory(images) if hasattr(model, "memory") else model.visual(images)[2]
    hidden = None
    probabilities, generated = [], []
    for _ in range(max_tokens):
        if gru_cache_enabled and not hasattr(model, "memory"):
            # Retain autograd through hidden state for the sampled policy. Do not
            # call inference_mode helpers or detach recurrent state here.
            logits, _, hidden = model.decode(prefix[:, -1:], memory, hidden)
        else:
            logits = model.decode(prefix, memory)
        if isinstance(logits, tuple):
            logits = logits[0]
        logits = logits[:, -1].float()
        logits = logits.masked_fill(torch.arange(logits.shape[-1], device=images.device)[None, :] < 2, -torch.inf)
        if not torch.isfinite(logits[:, 2:]).all():
            raise RuntimeError("nonfinite generation logits")
        distribution = torch.distributions.Categorical(logits=logits)
        token = distribution.sample() if sample else logits.argmax(-1)
        logp = distribution.log_prob(token).masked_fill(finished, 0)
        token = token.masked_fill(finished, 0)
        probabilities.append(logp)
        generated.append(token)
        prefix = torch.cat((prefix, token[:, None]), 1)
        finished = finished | token.eq(2)
        if bool(finished.all()):
            break
    return torch.stack(generated, 1), torch.stack(probabilities, 1)


def captions_from_tokens(tokens, vocab):
    captions = []
    for row in tokens.tolist():
        content = []
        for token in row:
            if token == 2:
                break
            if token not in (0, 1):
                content.append(vocab.tokens[token])
        captions.append(detokenize(content))
    return captions


def leave_one_out_baselines(rewards):
    """Rows are images, columns are independent captions from the same policy."""
    if rewards.ndim != 2 or rewards.shape[1] < 2:
        raise ValueError("RLOO requires at least two samples per image")
    return (rewards.sum(dim=1, keepdim=True) - rewards) / (rewards.shape[1] - 1)


def scst_loss(model, images, sample_ids, reward, *, vocab, max_tokens=64, gru_cache_enabled=False,
              samples_per_image=1, method="scst"):
    k = samples_per_image
    if method not in {"scst", "rloo"} or type(k) is not int or k < (2 if method == "rloo" else 1):
        raise ValueError("invalid policy method or samples_per_image")
    if len(sample_ids) != len(images):
        raise ValueError("image and reward ID counts differ")
    original_mode = model.training
    # Disable dropout in both branches while retaining gradients in sampled branch.
    model.eval()
    try:
        # cuDNN eval-mode RNN forward omits the reserve needed by backward.
        # Keep both policies in eval mode (dropout off) and use native GRU ops
        # so the sampled policy retains autograd on CUDA as it does on CPU.
        with torch.backends.cudnn.flags(enabled=False):
            # A standalone BF16 call may not have a preceding CE forward. Populate
            # autocast's parameter cache with gradients before the no-grad baseline.
            expanded = images if k == 1 else images.repeat_interleave(k, dim=0)
            sampled, logp = generate_policy(model, expanded, max_tokens=max_tokens, sample=True,
                                            gru_cache_enabled=gru_cache_enabled)
            if method == "scst":
                with torch.no_grad():
                    greedy, _ = generate_policy(model, images, max_tokens=max_tokens, sample=False,
                                                gru_cache_enabled=gru_cache_enabled)
        ids = [sample_id for sample_id in sample_ids for _ in range(k)]
        sampled_text = captions_from_tokens(sampled, vocab)
        rewards = logp.new_tensor(reward(ids, sampled_text))
        if method == "rloo":
            baselines = leave_one_out_baselines(rewards.view(len(images), k)).flatten()
            greedy_text = [None] * len(images)
        else:
            greedy_text = captions_from_tokens(greedy, vocab)
            baselines = logp.new_tensor(reward(sample_ids, greedy_text)).repeat_interleave(k)
        # The mean over B*K equally weights images regardless of K. No token normalization.
        loss = policy_loss(logp, sampled, rewards, baselines)
        stats = torch.stack((rewards, baselines, rewards - baselines), dim=1).tolist()
        lengths = eos_mask(sampled).sum(1).tolist()
        diagnostics = []
        for i, (sample_id, text, (r, b, a), tokens, length) in enumerate(
                zip(ids, sampled_text, stats, sampled.tolist(), lengths, strict=True)):
            row = {"id": sample_id, "sample": text, "greedy": greedy_text[i // k], "reward": r,
                   "baseline_reward": b, "advantage": a, "sample_eos": 2 in tokens, "sample_length": length}
            if k > 1:
                row["sample_index"] = i % k
            diagnostics.append(row)
        return loss, diagnostics
    finally:
        model.train(original_mode)
