"""Counterfactual inference views at fixed PortionNet weights and training statistics."""
from pathlib import Path

import torch
from foodlens.runtime import write_json
from scripts.ensemble import sha
from scripts.loop_formal_meal import visual_data
from scripts.loop_integrate import read
from scripts.supp_fusion import Replay, parser
from scripts.supp_fusion_heads import infer


def main(args):
    replay = Replay(args)
    root = args.loop / 'meal-extra'
    lock = read(root / 'protocol.json')
    features = [args.base / 'large', args.novel]
    for i, folder in enumerate(features):
        for enc in ('siglip2','dinov2'):
            path = folder / f'{enc}-nutrition-val.pt'
            if sha(path) != lock['features'][f'{i}/{path.name}']:
                raise ValueError('changed visual inputs')
    ids, four = visual_data(args.base/'locked-rgb/nutrition-val.jsonl',features,'val')
    if ids != replay.ids:
        raise ValueError('changed inference order')
    two = {k: tuple(t[:, :2] for t in v) for k, v in four.items()}
    for family, folder, bank, nviews in [('V4',root,two,2),('V3',args.loop/'meal-original',four,4)]:
        protocol = read(folder / 'protocol.json')
        if protocol['vocabulary'] != replay.names or protocol['config'] != lock['config']:
            raise ValueError('changed model')
        if any(lock['features'][k] != v for k,v in protocol['features'].items()):
            raise ValueError('original views changed')
        seeds = protocol['config']['seeds']
        scores = []
        for seed in seeds[::2] + seeds[1::2]:
            out, detail = infer(folder,protocol,seed,bank,family)
            replay.save(f'{family}_on{nviews}_{seed}',family[1],arr=out,details=detail)
            scores.append(out)
        mean = {k: torch.stack([torch.from_numpy(a[k]) for a in scores]).mean(0).numpy() for k in scores[0]}
        replay.save(f'{family}_on{nviews}_avg', family[1], arr=mean,
                    details=dict(seeds=seeds, train_views=2 if family=='V3' else 4, eval_views=nviews))
    write_json(args.out/'view_swap.json', dict(protocol='Only the inference views change. Use archived normalization and seed weights unchanged.', candidates=replay.plans))


if __name__ == '__main__':
    p = parser()
    p.add_argument('--novel', type=Path, required=True)
    main(p.parse_args())
