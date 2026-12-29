"""CPU replay of frozen V3, V4 and QuantityNet seed checkpoints; no validation labels."""
import time

import numpy as np
import torch

from foodlens.runtime import write_json
from scripts.ensemble import sha
from scripts.loop_formal_meal import visual_data
from scripts.loop_integrate import read
from scripts.loop_meal import PortionNet, predict
from scripts.loop_quantity import QuantityNet, estimate
from scripts.supp_fusion import Replay, parser


def standardized(state, features, is_quantity):
    result = []
    for j, (mu, sd) in enumerate(state['stats' if is_quantity else 'feature_stats']):
        x = torch.cat([features[k][j] for k in state['kinds']], -1)
        value = ((x.float() - mu) / sd).clamp(-8,8).half()
        if not torch.isfinite(value).all():
            raise ValueError('nonfinite features')
        result.append(value)
    return result


def predict_totals(net, x, g, stats):
    mu, sd = stats
    groups = []
    for a,b in zip(x.split(64), g.split(64), strict=True):
        value, *_ = estimate(net, a.flatten(0,1).float(), b.flatten(0,1).float(), mu, sd)
        groups.append((value * sd + mu).clamp_min(0).unflatten(0,a.shape[:2]).mean(1))
    return (torch.cat(groups),)


@torch.inference_mode()
def infer(folder, protocol, seed, features, name):
    isq = name == 'Q'
    path = folder / f'seed-{seed}.pt'
    signature = sha(path)
    if protocol['checkpoints'][path.name if isq else str(seed)] != signature:
        raise ValueError(f'checkpoint changed: {path}')
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['seed'] != seed or state['config'] != protocol['config']:
        raise ValueError(f'wrong trial {path}')
    x,g = standardized(state, features, isq)
    if isq:
        if not state['differences'] or state['config']['pair_weight'] != .6:
            raise ValueError('expected difference supervision')
        model = QuantityNet(state['dims'], state['prior'], state['config'])
        def forward():
            return predict_totals(model,x,g,state['targets'])
    else:
        if state['names'] != protocol['vocabulary']:
            raise ValueError('wrong class order')
        model = PortionNet(*state['dimensions'], state['prevalence'], state['config'])
        def forward():
            return predict(model,x,g,state['target_stats'])
    model.load_state_dict(state['parameters'])
    model.eval()
    warmup = forward()
    seconds = []
    for _ in range(3):
        start = time.perf_counter()
        pred = forward()
        seconds.append(time.perf_counter()-start)
        if not all(torch.equal(a,b) for a,b in zip(warmup,pred,strict=True)):
            raise ValueError('unstable prediction')
    output = dict(totals=pred[-1][:,:5].numpy(), count=pred[-1][:,5].numpy())
    if not isq:
        output.update(presence=pred[0].numpy(), mass=pred[1].numpy())
    meta = dict(checkpoint=signature, seed=seed, encoders=state['kinds'], train_s=state['history'][-1][-1],
                params=sum(p.numel() for p in model.parameters()), trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                ms_per_image_cpu=1000*np.median(seconds)/len(x), seconds_per_pass=seconds,
                batch=64, views=x.shape[1], threads=torch.get_num_threads())
    print(name,seed,meta,flush=True)
    return output, meta


def main(args):
    replay = Replay(args)
    reports, scores = {}, {}
    folders = {'V3': 'meal-original', 'Q': 'quant-difference','V4':'meal-extra'}
    for name,dirname in folders.items():
        folder = args.loop / dirname
        paths = [args.base / 'large'] + ([args.novel] if name == 'V4' else [])
        protocol = read(folder / 'protocol.json')
        if protocol['vocabulary'] != replay.names:
            raise ValueError('vocabulary changed')
        for i, p in enumerate(paths):
            for key in ('siglip2','dinov2'):
                feature = p / f'{key}-nutrition-val.pt'
                if sha(feature) != protocol['features'][f'{i}/{feature.name}']:
                    raise ValueError(f'changed features {feature}')
        ids, features = visual_data(args.base/'locked-rgb/nutrition-val.jsonl',paths,'val')
        if ids != replay.ids:
            raise ValueError('order changed')
        seeds = protocol['config']['seeds']
        scores[name] = {}
        reports[name] = {}
        for seed in seeds[::2]+seeds[1::2]:
            values, info = infer(folder, protocol, seed, features, name)
            reports[name][str(seed)] = info
            scores[name][seed] = values
            if name in ('V3','V4'):
                replay.save(f'{name}_{seed}',name[1],arr=values,details=info)
        original = replay.quantity if name == 'Q' else replay.blocks[int(name[1])-1]
        diffs = {}
        for field in values:
            avg = torch.stack([torch.from_numpy(x[field]) for x in scores[name].values()]).mean(0).numpy()
            diffs[field] = float(np.abs(avg - original[field]).max())
            if not np.isfinite(diffs[field]) or diffs[field] > (.00001 if field == 'presence' else .005):
                raise ValueError(f'CPU/GPU replay drift {name}: {diffs}')
        reports[name]['max_abs_diff_aggregated_vs_archive'] = diffs
        print(name,diffs,flush=True)
        del features
    # Align by original config position. Both heads use the same encoder set.
    for p,q in [(42,2026),(123,123),(777,777)]:
        if reports['V4'][str(p)]['encoders'] != reports['Q'][str(q)]['encoders']:
            raise ValueError('wrong backbones')
        replay.save(f'S4_{p}','4',arr=scores['V4'][p],totals=scores['Q'][q]['totals'],
                    total_note=f'QuantityNet seed {q}',details=dict(portion_seed=p,quantity_seed=q))
    write_json(args.out/'heads.json',dict(profile='CPU FP32 head only, cached normalized FP16 features, one warmup + median of three passes; wall time excludes IO, normalization, RGB encoding, voting and JSON',
                                          heads=reports, candidates=replay.plans))


if __name__ == '__main__':
    from pathlib import Path
    p = parser()
    p.add_argument('--novel', type=Path, required=True)
    main(p.parse_args())
