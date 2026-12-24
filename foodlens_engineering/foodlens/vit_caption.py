"""Frozen visual Transformer grids and a trainable autoregressive decoder."""
import math

import torch
from torch import nn
import torch.nn.functional as F


class ViTCaptioner(nn.Module):
    def __init__(self, cfg, vocab_size, name_tokens, patch_dim, image_dim):
        super().__init__()
        d = cfg["width"]
        self.cfg = cfg
        self.tokens = nn.Embedding(vocab_size, d, padding_idx=0)
        self.register_buffer("names", name_tokens)
        self.image = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(image_dim, d), nn.LayerNorm(d))
        self.patch = nn.Sequential(nn.Dropout(cfg["dropout"]), nn.Linear(patch_dim, d), nn.LayerNorm(d))
        self.name_norm = nn.LayerNorm(d)
        self.cats = nn.Embedding(len(name_tokens), d, padding_idx=0)
        self.positions = nn.Parameter(torch.randn(1, cfg["max_tokens"], d) * .15)
        self.locations = nn.Parameter(torch.randn(1, 16, d) * .12)
        self.name_pos = nn.Parameter(torch.randn(1, name_tokens.shape[1], d) * .15)
        self.in_drop = nn.Dropout(cfg["dropout"])
        layer = nn.TransformerDecoderLayer(d, cfg["heads"], 4*d, cfg["dropout"], activation="gelu",
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, cfg["layers"], norm=nn.LayerNorm(d))
        for param in self.decoder.parameters():
            if param.ndim > 1:
                nn.init.xavier_uniform_(param)
        nn.init.normal_(self.tokens.weight, std=d**-.5)
        with torch.no_grad():
            self.tokens.weight[0].zero_()
        self.register_buffer("causal", torch.ones(cfg["max_tokens"], cfg["max_tokens"],
                                                   dtype=torch.bool).triu(1), persistent=False)

    def memory(self, grid, image, categories):
        if self.training:
            categories = categories.masked_fill(torch.rand_like(categories.float()) <
                                                 self.cfg["category_dropout"], 0)
        words = self.names[categories]
        text = self.name_norm(self.tokens(words)) + self.name_pos
        text = text.masked_fill(words.eq(0).unsqueeze(-1), 0.)
        # Zero is the explicit unknown class. At inference category IDs always
        # come from an image classifier, never the annotated manifest.
        return torch.cat((self.image(image)[:, None], self.patch(grid)+self.locations,
                          self.cats(categories)[:, None], text), 1)

    def forward(self, ids, memory, *, last=False):
        n = ids.size(1)
        x = self.tokens(ids)*math.sqrt(self.tokens.embedding_dim) + self.positions[:, :n]
        h = self.decoder(self.in_drop(x), memory, tgt_mask=self.causal[:n, :n], tgt_is_causal=True)
        return F.linear(h[:, -1] if last else h, self.tokens.weight)


@torch.no_grad()
def beam_search(model, memory, width, length_penalty=.85):
    """Per-image beams. Completed hypotheses keep their exact length and score."""
    n, device = len(memory), memory.device
    beams = torch.ones((n, width, 1), dtype=torch.long, device=device)
    ended = torch.zeros((n, width), dtype=torch.bool, device=device)
    scores = torch.full((n, width), -torch.inf, device=device)
    scores[:, 0] = 0
    lengths = torch.zeros_like(scores)
    context = memory.repeat_interleave(width, 0)
    batch = torch.arange(n, device=device)[:, None]
    for i in range(model.cfg["max_tokens"]):
        flat = beams.flatten(0, 1)
        logits = model(flat, context, last=True).float()
        if not torch.isfinite(logits).all():
            raise ValueError("invalid beam logits")
        logits[:, :2] = -torch.inf
        logits[:, 3] = -torch.inf
        if i >= 3:
            match = (flat[:, :-2] == flat[:, [-2]]) & (flat[:, 1:-1] == flat[:, [-1]])
            a, b = match.nonzero(as_tuple=True)
            logits[a, flat[a, b+2]] = -torch.inf
        logp = logits.log_softmax(-1).view(n, width, -1)
        logp.masked_fill_(ended[:, :, None], -torch.inf)
        logp[:, :, 0].masked_fill_(ended, 0.)
        raw = logp + scores[:, :, None]
        lengths = lengths + (~ended).float()
        norm = ((5+lengths)/6)**length_penalty
        next_scores, choices = (raw/norm[:, :, None]).flatten(1).topk(width, 1)
        parent = choices // raw.shape[2]
        word = choices % raw.shape[2]
        scores = raw[batch, parent, word]
        lengths = lengths[batch, parent]
        beams = torch.cat((beams[batch, parent], word.unsqueeze(2)), 2)
        ended = ended[batch, parent] | word.eq(2)
        if ended.all():
            break
    return beams, next_scores



class DecoderEnsemble(nn.Module):
    """Combine next-token distributions from independently trained decoders."""
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.cfg = models[0].cfg
        if any(m.cfg["max_tokens"] != self.cfg["max_tokens"] for m in models):
            raise ValueError("sequence limits must agree")

    def forward(self, ids, memory, *, last=False):
        logp = [m(ids, ctx, last=last).float().log_softmax(-1)
                for m, ctx in zip(self.models, memory.unbind(1), strict=True)]
        return torch.logsumexp(torch.stack(logp), 0) - math.log(len(logp))
