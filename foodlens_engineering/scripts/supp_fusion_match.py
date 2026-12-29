"""Matched four-view PortionNet trials. Hold shape, training rows and RNG fixed.

The SigLIP2 arm accepts an all-zero placeholder in place of standardized
DINOv2 features. Its prediction path does not need a DINOv2 encoder.
"""
import argparse
import hashlib
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from foodlens.runtime import write_json
from scripts.ensemble import sha
from scripts.loop_integrate import read
from scripts.loop_meal import PortionNet, fit, inputs, normalize, predict
from scripts.rgb_probe import train_rows
from scripts.rgb_nutrition import targets


def init_digest(seed, data, y, names, cfg):
    torch.manual_seed(seed)
    net = PortionNet(*(x[0].size(-1) for x in data), y[:, :len(names)].mean(0), cfg)
    digest = hashlib.sha256()
    for name, v in net.state_dict().items():
        digest.update(name.encode())
        digest.update(v.cpu().numpy().tobytes())
    return digest.hexdigest(), sum(v.numel() for v in net.parameters())


@torch.inference_mode()
def restore_features(state, available, device):
    """The masked model needs only SigLIP2. Never read DINOv2 for that arm."""
    zeros = state['config']['zero_standardized_prefix']
    result = []
    for j,(mu,sd) in enumerate(state['feature_stats']):
        n = zeros[j]
        kinds = ['siglip2'] if n else state['kinds']
        raw = torch.cat([available[k][j] for k in kinds], -1)
        x = ((raw.to(device=device,dtype=torch.float) - mu[n:].to(device)) / sd[n:].to(device)).clamp(-8,8).half()
        result.append(torch.nn.functional.pad(x,(n,0)) if n else x)
    return result


@torch.inference_mode()
def replay_checkpoint(state, available, device):
    x,g = restore_features(state,available,device)
    net = PortionNet(*state['dimensions'],state['prevalence'],state['config']).to(device)
    net.load_state_dict(state['parameters'])
    return predict(net,x,g,[v.to(device) for v in state['target_stats']])


def main(args):
    args.out = args.out / 'encoder_match'
    args.out.mkdir(parents=True, exist_ok=True)
    use_gpu = args.device == 'cuda'
    if use_gpu and not torch.cuda.is_bf16_supported():
        raise RuntimeError('GPU trial requires BF16')
    protocol = read(args.loop / 'meal-extra/protocol.json')
    cfg = read(args.config)
    if cfg != protocol['config']:
        raise ValueError('unexpected config')
    data_args = SimpleNamespace(device=args.device, data=args.data, rgb=args.base / 'locked-rgb',
                                features=[args.base / 'large', args.novel], encoders=['dinov2','siglip2'])
    (ids, query), arrays, hashes = inputs(data_args)
    if hashes != protocol['features'] or len(ids) != 2338 or len(query) != 414:
        raise ValueError('unexpected feature set')
    names, y = targets(train_rows(data_args, 'nutrition', ids), data_args.device)
    if names != protocol['vocabulary']:
        raise ValueError('wrong training vocabulary')
    dims = [v.shape[-1] for v in arrays[0]['dinov2']]
    stats, data = normalize(arrays, data_args.encoders, args.device)
    validation = arrays[1]
    del arrays
    settings = dict(features=hashes, vocabulary=names,
        config=cfg, train=len(ids), val=len(query), seeds=args.seeds, masked_dimensions=dims,
        device=args.device, compute='BF16 autocast' if use_gpu else 'FP32', feature_storage='standardized FP16',
        accelerator=torch.cuda.get_device_name(0) if use_gpu else None, threads=torch.get_num_threads(),
        train_sha256=sha(args.data/'annotations/train.jsonl'),
        design='paired init, same RNG, masked arm replaces DINOv2 channels by zeros AFTER standardization')
    lock = args.out / 'protocol.json'
    if lock.exists() and read(lock) != settings:
        raise ValueError('output belongs to a different run')
    write_json(lock, settings)
    for arm in ('dual', 'sig'):
        if arm == 'sig':
            for pair, n in zip(data, dims, strict=True):
                for split in pair:
                    split[..., :n].zero_()
        folder = args.out / arm
        folder.mkdir(exist_ok=True)
        data_args.out = folder
        for seed in args.seeds:
            dest = folder / f'meta-{seed}.json'
            ckpt = folder / f'seed-{seed}.pt'
            path = folder / f'scores-{seed}.json'
            if dest.exists():
                existing = read(dest)
                if sha(ckpt) != existing['checkpoint'] or sha(path) != existing['scores']:
                    raise ValueError('previous trial changed')
                continue
            if path.exists() or ckpt.exists():
                raise ValueError('refusing to overwrite incomplete run')
            digest, params = init_digest(seed, data, y, names, cfg)
            arm_cfg = dict(cfg, zero_standardized_prefix=dims if arm == 'sig' else [0, 0])
            if use_gpu:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            p, m, t = fit(data_args, arm_cfg, y, names, data_args.encoders, seed, data, stats)
            if use_gpu:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            state = torch.load(ckpt, weights_only=True, map_location='cpu')
            write_json(path, dict(ids=query, presence=p.tolist(), mass=m.tolist(), count=t[:,5].tolist(), totals=t[:,:5].tolist()))
            info = dict(arm=arm, seed=seed, init_sha256=digest, trainable=params, params=params,
                        after_fit_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
                        gpu_rng_sha256=hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest() if use_gpu else None,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated() if use_gpu else None,
                        peak_reserved_bytes=torch.cuda.max_memory_reserved() if use_gpu else None,
                        checkpoint=sha(ckpt), seconds_train=state['history'][-1][-1],
                        seconds_incl_restore_predict=elapsed, history=state['history'], scores=sha(path))
            available = {'siglip2':validation['siglip2']} if arm == 'sig' else validation
            verified = replay_checkpoint(state,available,args.device)
            info['replayed_from'] = sorted(available)
            info['max_abs_reload_diff'] = [float((a-b).abs().max()) for a,b in zip((p,m,t),verified,strict=True)]
            if not all(torch.equal(a,b) for a,b in zip((p,m,t),verified,strict=True)):
                raise ValueError('restored predictions changed')
            if arm == 'sig':
                other = read(args.out / 'dual' / f'meta-{seed}.json')
                if any(other[key] != info[key] for key in ('init_sha256','after_fit_rng_sha256','gpu_rng_sha256')):
                    raise ValueError('paired randomness changed')
            write_json(dest, info)
            print(arm, seed, info, flush=True)


def export(args):
    from scripts.supp_fusion import Replay
    root = args.out
    args.out = root.parent
    args.config = args.formal_config
    replay = Replay(args)
    for arm in ('dual', 'sig'):
        values = []
        for seed in args.seeds:
            folder = root / arm
            path = folder / f'scores-{seed}.json'
            meta = read(folder / f'meta-{seed}.json')
            data = read(path)
            if sha(path) != meta['scores'] or data.pop('ids') != replay.ids:
                raise ValueError('misaligned scores')
            arr = {k:np.asarray(v) for k,v in data.items()}
            replay.save(f'Enc_{arm}_{seed}', '4', arr=arr, details=meta)
            values.append(arr)
        avg = {key:np.mean([v[key] for v in values],axis=0) for key in values[0]}
        replay.save(f'Enc_{arm}_avg', '4', arr=avg, details=dict(seeds=args.seeds,arm=arm))
    write_json(root / 'predictions.json', replay.plans)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'loop', 'novel', 'out', 'previous'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('../data'))
    parser.add_argument('--config', type=Path, default=Path('configs/loop/meal.json'))
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 777])
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--formal-config', type=Path, default=Path('configs/loop/formal.json'))
    args = parser.parse_args()
    main(args)
    export(args)
