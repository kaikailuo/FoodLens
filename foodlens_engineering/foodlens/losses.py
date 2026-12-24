import torch
from torch.nn import functional as F


def token_loss(logits, targets):
    count = targets.ne(0).sum().clamp_min(1)
    # Flatten tokens to use the deterministic CUDA NLL kernel. The 3D path
    # dispatches to nll_loss2d, which rejects strict determinism on torch 2.8.
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                           ignore_index=0, reduction="sum") / count


def hybrid_loss(output, batch, statistics, lambdas=(1.0, 1.0, 1.0), *, mse_fraction=0.0):
    sequence = token_loss(output["logits"], batch["targets"])
    mask = batch["item_mask"]
    if mask.any():
        weights = F.smooth_l1_loss((output["weights"][mask] - statistics.weight_mean) / statistics.weight_std,
            (batch["weights"][mask] - statistics.weight_mean) / statistics.weight_std)
    else:
        weights = output["weights"].sum() * 0
    means = output["totals"].new_tensor(statistics.total_mean)
    scales = output["totals"].new_tensor(statistics.total_std).clamp_min(1e-6)
    predicted = (output["totals"] - means) / scales
    expected = (batch["totals"] - means) / scales
    totals = F.smooth_l1_loss(predicted, expected)
    if mse_fraction:
        totals = (1 - mse_fraction) * totals + mse_fraction * F.mse_loss(predicted, expected)
    result = {"loss": lambdas[0]*sequence + lambdas[1]*weights + lambdas[2]*totals,
              "sequence": sequence, "weight": weights, "total": totals}
    if "presence" in output:
        logits = output["presence"].float()
        classes = torch.arange(4, 4 + logits.shape[-1], device=logits.device)
        labels = (batch["targets"][:, :, None] == classes).any(dim=1).float()
        presence = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=logits.new_tensor(5.))
        result["presence"] = presence
        result["loss"] = result["loss"] + presence
    return result
