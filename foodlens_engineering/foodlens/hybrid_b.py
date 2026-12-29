"""Opt-in Caption B -> Hybrid adaptation. No English or auxiliary classifier rows."""
from dataclasses import replace
import math
import torch
from torch import nn

from .models import CaptionB, Hybrid, ModelConfig, grid_positions, sinusoidal, causal_mask
from .ingredients import IngredientVocabulary
from .schema import TOTAL_FIELDS, assemble, validate_record
from .decode import GenerationConfig


class GridHybrid(Hybrid):
    """V2 with an extra entry point for frozen, precomputed CNN maps."""
    def decode(self, inputs, memory):
        # The mask is causal by construction. Avoid a synchronous GPU mask test.
        if self.presence is not None:
            return super().decode(inputs, memory)
        tokens = self.embedding(inputs) * math.sqrt(self.config.hidden)
        tokens = tokens + sinusoidal(inputs.shape[1], self.config.hidden,
                                     device=tokens.device, dtype=tokens.dtype)
        states = self.decoder(tokens, memory, tgt_mask=causal_mask(inputs.shape[1], inputs.device),
                              tgt_key_padding_mask=inputs.eq(0), tgt_is_causal=True)
        return self.output(states), states

    def encode_grid(self, grid):
        v = grid.mean((-2, -1))
        z = self.visual.projection(v).tanh()
        tokens = self.grid_projection(grid.flatten(2).transpose(1, 2))
        tokens = tokens + grid_positions(*grid.shape[-2:], self.config.hidden,
                                         device=grid.device, dtype=tokens.dtype)
        return tokens, v, z

    def encode(self, images):
        return self.encode_grid(self.visual.features(images))

    def from_grid(self, grid, inputs, boundaries):
        memory, v, z = self.encode_grid(grid)
        logits, states = self.decode(inputs, memory)
        selected = states.gather(1, boundaries.unsqueeze(-1).expand(-1, -1, states.shape[-1]))
        conditions = z[:, None].expand(-1, boundaries.shape[1], -1)
        return dict(logits=logits, states=states,
                    weights=self.weight_head(torch.cat((selected, conditions), -1)).squeeze(-1),
                    totals=self.total_head(torch.cat((v, z), -1)))


class HybridB(GridHybrid):
    architecture_version = "hybrid_b_v1"

    def __init__(self, vocabulary_size, config=None):
        # Construct the entire V2 first. Identical seeds give identical common tensors.
        super().__init__(vocabulary_size, config)
        c = self.config
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            c.hidden, c.heads, c.feedforward, c.dropout, batch_first=True),
            c.layers, enable_nested_tensor=False)
        for layer in self.encoder.layers:
            for p in layer.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

    def encode_grid(self, grid):
        tokens, v, z = super().encode_grid(grid)
        return self.encoder(tokens), v, z


def transplant(model, source, *, encoder=False, decoder=False):
    """Strict module allowlist, including BN buffers. The 2-D positions are analytic."""
    if not isinstance(source, CaptionB) or source.global_only:
        raise ValueError("a grid Caption B is required")
    if any(getattr(source.config, k) != getattr(model.config, k)
           for k in ('backbone', 'hidden', 'heads', 'layers', 'feedforward')):
        raise ValueError("incompatible B configuration")
    modules = ['visual.features']
    if encoder:
        modules.extend(['grid_projection', 'encoder'])
    if decoder:
        modules.append('decoder')
    copied = []
    for name in modules:
        state = source.get_submodule(name).state_dict()
        module = model.get_submodule(name)
        module.load_state_dict(state, strict=True)
        for k, v in module.state_dict().items():
            if not torch.equal(v, state[k]):
                raise ValueError(f"transfer mismatch {name}.{k}")
            copied.append(f"{name}.{k}")
    return copied


def restore_supplement(path, device="cpu"):
    """Load trusted full training checkpoints, strict vocabulary and architecture."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cls = {'hybrid_b_v1': HybridB, 'hybrid_v2': GridHybrid}[ck['architecture_version']]
    vocab = IngredientVocabulary.restore(ck['ingredient_vocabulary'])
    if vocab.tokens != ck['vocab']:
        raise ValueError("vocabulary mismatch")
    config = ModelConfig(**ck['model_config'])
    model = cls(len(vocab), replace(config, pretrained=False))
    model.config = config
    model.load_state_dict(ck['model'], strict=True)
    return model.to(device).eval(), vocab, ck


@torch.inference_mode()
def generate_batch(model, rgb, vocab, limits=GenerationConfig()):
    """Batched form of predict_hybrid_v2. No labels or teacher-forced prefixes."""
    model.eval()
    memory, v, z = model.encode(rgb)
    totals = model.total_head(torch.cat((v, z), -1)).tolist()
    n = len(rgb)
    prefix = torch.ones(n, 1, device=rgb.device, dtype=torch.long)
    ids = torch.arange(len(vocab), device=rgb.device)[None, :]
    last = prefix[:, 0] + 2
    active = torch.ones_like(last, dtype=torch.bool)
    logits, _ = model.decode(prefix, memory)
    steps = []
    for _ in range(min(limits.max_items, limits.max_tokens)):
        scores = logits[:, -1]
        valid = torch.isfinite(scores).all(-1)
        legal = (ids == 2) | (ids > last[:, None])
        token = scores.masked_fill(~legal, -torch.inf).argmax(-1)
        token = torch.where(active & valid, token, torch.where(active, -1, 2))
        active = token > 3
        if not active.any():
            steps.append((token, torch.zeros_like(token, dtype=torch.float)))
            break
        last = torch.where(active, token, last)
        prefix = torch.cat((prefix, token.clamp_min(2)[:, None]), 1)
        logits, states = model.decode(prefix, memory)
        w = model.weight_head(torch.cat((states[:, -1], z), -1)).squeeze(-1)
        steps.append((token, w))
    tokens, weights = (torch.stack(column, 1).tolist() for column in zip(*steps))
    predictions = []
    for nums, seq, grams in zip(totals, tokens, weights, strict=True):
        items, failures, raw = [], [], []
        stop = 'max_items' if limits.max_items <= limits.max_tokens else 'max_tokens'
        for token, w in zip(seq, grams, strict=True):
            if token == -1:
                stop = 'nonfinite_logits'
                failures.append({'reason': stop})
                break
            raw.append(token)
            if token == 2:
                stop = 'eos'
                break
            if math.isfinite(w) and w >= 0:
                items.append(dict(name=vocab.tokens[token], weight_g=w))
            else:
                failures.append(dict(reason='nonfinite_or_negative_weight', class_id=token,
                                     weight_g=w if math.isfinite(w) else None))
        bad = [k for k, x in zip(TOTAL_FIELDS, nums) if not math.isfinite(x) or x < 0]
        record = assemble(items, [x if math.isfinite(x) and x >= 0 else 0. for x in nums])
        for k in bad:
            record[k] = None
        predictions.append(dict(raw_token_ids=raw, record=record, invalid_total_fields=bad,
                                failures=failures, truncated=stop != 'eos', stop_reason=stop,
                                schema_errors=validate_record(record), discarded_unclosed_tokens=[]))
    return predictions
