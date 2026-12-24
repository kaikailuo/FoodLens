"""Supervised probes for frozen RGB representations. All fitted quantities come from Train."""
import torch
import torch.nn.functional as F


def centered(train, query):
    mean = train.mean(0)
    return F.normalize(train - mean), F.normalize(query - mean)


def ridge_logits(train, labels, query, penalty=0.6):
    train, query = centered(train, query)
    gram = train.T @ train
    gram.diagonal().add_(penalty)
    return query @ torch.linalg.solve(gram, train.T @ labels)


def local_votes(train, labels, query, scale=13.0):
    train, query = centered(train, query)
    # A soft nearest-neighbour vote retains evidence for several similar dishes.
    return torch.cat([((chunk @ train.T) * scale).softmax(1) @ labels
                      for chunk in query.split(768)])


def stratified_indices(labels):
    """Reserve every fifth image within each category, keeping singletons for fitting."""
    counts, fit, hold = {}, [], []
    for i, value in enumerate(labels):
        counts[value] = counts.get(value, 0) + 1
        (hold if counts[value] % 5 == 0 else fit).append(i)
    if not hold:
        raise ValueError("no training examples available for calibration")
    return fit, hold


def calibrate(outputs, y):
    # Fit nonnegative coefficients with a shared temperature on held-out Train images.
    x = torch.stack(outputs, dim=-1).double()
    x -= x.mean(1, keepdim=True)
    scale = x.square().mean((0, 1)).sqrt().clamp_min(1e-8)
    x /= scale
    params = torch.zeros(len(outputs), dtype=x.dtype, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([params], max_iter=45, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        w = F.softplus(params)
        loss = F.cross_entropy(x @ w, y) + .002 * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return (F.softplus(params.detach()) / scale).float()


def kernel_ridge(gram, cross, y, penalty, folds=None):
    """Exact leave-out predictions with an unpenalized intercept.

    The inverse projected off the constant function is the label-to-dual-coefficient
    map. Its diagonal gives the leave-one-out correction, including the intercept.
    """
    if penalty <= 0 or len(y) <= 1:
        raise ValueError("positive penalty and at least two samples required")
    reg = gram.double().clone()
    reg.diagonal().add_(penalty)
    inv = torch.cholesky_inverse(torch.linalg.cholesky(reg))
    u = inv.sum(1)
    intercept = (u @ y.double()) / u.sum()
    projection = inv - u[:, None] * u[None, :] / u.sum()
    coef = projection @ y.double()
    if folds is None:
        residual = coef / projection.diagonal()[:, None]
    else:
        if not 2 <= folds <= len(y):
            raise ValueError("invalid number of folds")
        # Block PRESS holds out contiguous training runs together. The inverse
        # on each held-out block is equivalent to refitting on its complement.
        residual = torch.empty_like(coef)
        for j in range(folds):
            sl = slice(j*len(y)//folds, (j+1)*len(y)//folds)
            residual[sl] = torch.linalg.solve(projection[sl, sl], coef[sl])
    return (y - residual).float(), (cross.double() @ coef + intercept).float()


def micro_threshold(scores, labels):
    grid = torch.arange(.08, .51, .01, device=scores.device)
    pred = scores[None] >= grid[:, None, None]
    tp = (pred & labels.bool()[None]).sum((1, 2))
    f1 = 2 * tp / (pred.sum((1, 2)) + labels.sum()).clamp_min(1)
    best = int(f1.argmax())
    return float(grid[best]), float(f1[best])
