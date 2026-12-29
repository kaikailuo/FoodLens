"""Randomize the second endpoint after the shared forward pass."""
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch


class Shuffler:
    def __init__(self, rows, seed):
        if not rows or any(r['split'] != 'train' for r in rows):
            raise ValueError("training rows only")
        self.items = [{(v['name'], v['weight_g']) for v in r['target']['items']} for r in rows]
        self.ids = np.asarray([r['dish_id'] for r in rows])
        if len(set(self.ids)) != len(rows):
            raise ValueError('duplicate ID')
        self.rng = np.random.default_rng(7919 + seed)
        self.stats = Counter()

    def permutation(self, a, b, view):
        n = len(a)
        # Proper containment in either direction is forbidden, even for nonadjacent meals.
        strict = np.array([[self.items[i] < self.items[j] or self.items[i] > self.items[j]
                            for j in b] for i in a])
        same = self.ids[a, None] == self.ids[b]
        original = self.ids[b, None] == self.ids[b]
        cross = view[:, None] != view
        invalid = same | original | strict
        # Minimum prohibited count, then minimum cross-view count, then random tie break.
        cost = (n+1)**2 * invalid + (n+1)*cross + self.rng.random((n, n))
        row, col = linear_sum_assignment(cost)
        assert np.array_equal(row, np.arange(n)) and sorted(col) == list(range(n))
        self.stats.update(batch=1, links=n, moved=int((col != row).sum()),
                          fallback=int(invalid[row,col].any()))
        for key, mask in dict(self_pair=same, original=original, strict=strict,
                              invalid=invalid, cross_view=cross).items():
            self.stats[key] += int(mask[row,col].sum())
        return col

    def __call__(self, a, b, view):
        host = torch.stack((a,b,view)).detach().cpu().numpy()
        return torch.as_tensor(self.permutation(*host), device=a.device)


def differences(before, after, target, a, b, order):
    return after[order] - before, target[b[order]] - target[a]
