"""Paired full-data Caption B transfer on one GPU. See configs/supp_transfer.json."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import gc
import hashlib
import json
from pathlib import Path
import time
import torch
from torchvision.models import resnet18
from foodlens import training as t
from foodlens.checkpoint import seed_everything, save_checkpoint, load_checkpoint
from foodlens.data import (TrainStatistics, NutritionDataset, RGBManifestDataset,
                           collate_hybrid, read_jsonl, sha256)
from foodlens.hybrid_b import GridHybrid, HybridB, transplant, restore_supplement, generate_batch
from foodlens.ingredients import IngredientVocabulary
from foodlens.losses import token_loss, hybrid_loss
from torch.nn import functional as F
from foodlens.models import ModelConfig
from foodlens.runtime import write_json, write_jsonl, append_log
from scripts.check_visual_transfer import compare

timer = time.perf_counter


def digest(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def signatures(model):
    return {name: digest(v) for name, v in model.state_dict().items()}


def rng():
    return dict(cpu=digest(torch.get_rng_state()), cuda=digest(torch.cuda.get_rng_state()))


def checked_source(a, design):
    assert sha256(a.caption) == design['caption_sha256']
    net, _, ck = t.restore_model(a.caption)
    meta = ck['metadata']
    assert (meta['model_family'], meta['checkpoint_role'], meta['train_config']['method']) == ('B','best','ce')
    assert meta['input_hashes']['manifest'] == sha256(a.data/'caption_manifest.jsonl')
    best = [r for r in read_jsonl(a.caption.parent/'epochs.jsonl') if r['improved']][-1]
    assert best['epoch'] == 26 and best['update'] == ck['step'] == 28860
    assert sha256(a.imagenet).startswith('f37072fd')
    ref = torch.load(a.imagenet, map_location='cpu', weights_only=True)
    delta = compare(ck['model'], ref)
    assert delta['changed'] and all(k.startswith('layer4.') for k in delta['changed'])
    cnn = resnet18(weights=None)
    cnn.load_state_dict(ref, strict=True)
    write_json(a.out/'source.json', dict(caption=str(a.caption.resolve()), sha256=sha256(a.caption),
        configuration=ck['model_config'], best=best, train=meta['train_config'], role=meta['checkpoint_role'],
        model_family=meta['model_family'], inputs=meta['input_hashes'], imagenet=str(a.imagenet.resolve()),
        imagenet_sha256=sha256(a.imagenet), cnn_changes=delta, source_tensor_hashes=signatures(net)))
    write_jsonl(a.out/'source_epochs.jsonl', read_jsonl(a.caption.parent/'epochs.jsonl'))
    return net.eval(), torch.nn.Sequential(*list(cnn.children())[:-2]).eval()


def load_data(a, cfg):
    train = NutritionDataset(a.data/'annotations/train.jsonl', a.data, split='train')
    val = NutritionDataset(a.data/'annotations/val.jsonl', a.data, split='val')
    truth = {r['dish_id']:r['target'] for r in val.rows}
    assert len(train) == 2338 and len(val) == len(truth) == 414
    assert set(truth).isdisjoint(r['dish_id'] for r in train.rows)
    vocab, stats = IngredientVocabulary.fit(train.rows), TrainStatistics.fit(train.rows)
    assert len(vocab) == 155
    write_json(a.out/'train_statistics.json', dict(vocab=vocab.metadata(), stats=asdict(stats)))
    write_jsonl(a.out/'rgb_val.jsonl', [dict(id=r['dish_id'], image=r['image']) for r in val.rows])
    blind = RGBManifestDataset(a.out/'rgb_val.jsonl', a.data)
    with ThreadPoolExecutor(max_workers=6) as pool:
        examples = list(pool.map(train.__getitem__, range(len(train))))
        images = list(pool.map(blind.__getitem__, range(len(blind))))
    assert list(truth) == [row['id'] for row in images]
    rgb = torch.stack([row['image'] for row in images]).cuda()
    paired = NutritionDataset(a.data/'annotations/train.jsonl', a.data, split='train', train_transform=True)
    for i in range(16):
        torch.manual_seed(i)
        x = paired[i]['image']
        torch.manual_seed(i)
        image = examples[i]['image']
        assert torch.equal(x, image.flip(-1) if torch.rand(1) < .5 else image)
    batch = collate_hybrid(examples, vocab, cfg.max_tokens)
    mask=batch['item_mask']
    expected=torch.arange(1,1+mask.size(1)).expand_as(mask)
    assert torch.equal(batch['boundaries'][mask],expected[mask])
    train_rgb = batch.pop('images')
    ids = batch.pop('ids')
    write_json(a.out/'train_ids.json', ids)
    print('Train/Val/RGB/vocab/length',len(ids),len(truth),rgb.shape,len(vocab),batch['inputs'].shape,flush=True)
    return vocab, stats, {k:v.cuda() for k,v in batch.items()}, train_rgb, rgb, truth


@torch.no_grad()
def frozen_grids(cnn, x, bs):
    # The flip is applied to RGB, before the CNN, never to an already-computed map.
    cnn = cnn.eval().cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        grids = torch.cat([cnn(b.cuda().flip(-1) if flip else b.cuda())
                           for flip in (False, True) for b in x.split(bs)])
    cnn.cpu()
    assert grids.shape == (2*len(x),512,7,7) and grids.dtype == torch.bfloat16
    return grids


def build_step(net, stats, cfg, grid, batch, dest):
    """Capture the deterministic, fixed-shape V2 forward/backward, without AdamW.
    No loss for PAD, and position j is precisely the consumed j-th class.
    Keep both a full V2 reference check and a graph replay check before fitting.
    """
    params = [p for p in net.parameters() if p.requires_grad]
    net.train()
    assert not net.visual.features.training
    means = torch.tensor(stats.total_mean, device=grid.device)
    scales = torch.tensor(stats.total_std, device=grid.device).clamp_min(1e-6)
    def gradients(x, b, reference=False):
        net.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if reference:
                y = net.from_grid(x, b['inputs'], b['boundaries'])
                parts = hybrid_loss(y, b, stats, cfg.loss_weights)
                parts = torch.stack([parts[key] for key in ('sequence','weight','total')])
            else:
                memory, v, z = net.encode_grid(x)
                logits, states = net.decode(b['inputs'], memory)
                h = states[:,1:]
                weights = net.weight_head(torch.cat((h,z[:,None].expand(-1,h.size(1),-1)),-1)).squeeze(-1)
                totals = net.total_head(torch.cat((v,z),-1))
                ce = token_loss(logits, b['targets'])
                mask = b['item_mask']
                grams = F.smooth_l1_loss((weights-stats.weight_mean)/stats.weight_std,
                                          (b['weights']-stats.weight_mean)/stats.weight_std,reduction='none')
                weight = (grams*mask).sum() / mask.sum().clamp_min(1)
                mean, scale = means.to(totals), scales.to(totals)
                total = F.smooth_l1_loss((totals-mean)/scale, (b['totals']-mean)/scale)
                parts = torch.stack([ce,weight,total])
            loss = parts.sum()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params,cfg.gradient_clip,foreach=True)
        return torch.cat([parts.detach(),norm.reshape(1)])
    seed_everything(cfg.seed)
    probe=gradients(grid,batch,True)
    refgrads = [p.grad.clone() for p in params]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            gradients(grid,batch)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        logged = gradients(grid,batch)
    captured = [p.grad for p in params]
    seed_everything(cfg.seed)
    graph.replay()
    torch.testing.assert_close(logged,probe,atol=2e-6,rtol=2e-6)
    maxdiff = max(float((u-v).abs().max()) for u,v in zip(captured,refgrads,strict=True))
    assert maxdiff < 2e-6, maxdiff
    grads = {name:float(p.grad.norm()) for name,p in net.named_parameters() if p.requires_grad}
    assert all(torch.isfinite(probe)) and all(p.grad is None for p in net.visual.features.parameters())
    for mod in ['grid_projection','visual.projection','decoder','embedding','weight_head','total_head','output'] + (
            ['encoder'] if hasattr(net,'encoder') else []):
        assert any(k.startswith(mod+'.') and v > 0 for k,v in grads.items()), mod
    write_json(dest/'probe.json',dict(parts_norm=probe.tolist(),graph_parts_norm=logged.tolist(),
               max_grad_abs_diff=maxdiff,gradients=grads,batch=len(grid),dtype=str(grid.dtype),
               peak=torch.cuda.max_memory_allocated()))
    def step(x,b,opt):
        if len(x)==len(grid):
            grid.copy_(x)
            for k,v in b.items():
                batch[k].copy_(v)
            graph.replay()
            out=logged.clone()
            opt.step()
        else:
            # A separate final batch of two, with no padding of the sample axis.
            out=gradients(x,b,True)
            opt.step()
            for p,g in zip(params,captured,strict=True):
                p.grad=g
        return out
    return step


def schedule(n, seed, epoch):
    # Same shuffle generator as training._loader; explicit independent CPU flip stream.
    order = torch.cat(list(torch.utils.data.DataLoader(torch.arange(n),batch_size=16,shuffle=True,
                      generator=torch.Generator().manual_seed(seed+epoch))))
    flips = (torch.rand(n, generator=torch.Generator().manual_seed(1000000+seed*64+epoch)) < .5).long()
    assert torch.equal(order.sort().values, torch.arange(n))
    return order, flips


def infer(net, rgb, vocab, size, cfg):
    torch.cuda.synchronize()
    start = timer()
    limits = t.GenerationConfig(cfg.max_tokens, cfg.max_items)
    rows = [r for x in rgb.split(size) for r in generate_batch(net,x,vocab,limits)]
    torch.cuda.synchronize()
    return rows, timer()-start


def run(a, design, cfg, arm, bnet, inet, features, data, hashes, initial):
    seed, spec = cfg.seed, design['arms'][arm]
    dest = a.out/arm/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'summary.json').exists():
        if not a.resume:
            raise FileExistsError(dest)
        return
    vocab, stats, batch, rgb, truth = data
    cls = GridHybrid if spec['architecture']=='hybrid_v2' else HybridB
    original = ModelConfig(**cfg.model)
    seed_everything(seed)
    net = cls(len(vocab), replace(original,pretrained=False))
    net.config = original
    net.initialize_regression(stats)
    before = signatures(net)
    for name, h in before.items():
        assert h == initial[name], name
    if spec['cnn']=='B':
        copied = transplant(net,bnet,encoder=spec['encoder'],decoder=spec['decoder'])
    else:
        net.visual.features.load_state_dict(inet.state_dict(), strict=True)
        copied = ['visual.features.'+k for k in inet.state_dict()]
        assert all(torch.equal(v,inet.state_dict()[k]) for k,v in net.visual.features.state_dict().items())
    after = signatures(net)
    assert all(after[k]==before[k] for k in after if k not in copied)
    seed_everything(seed)
    metadata = dict(model_family='hybrid',architecture_version=net.architecture_version,
                   train_config=asdict(cfg),input_hashes=hashes,transfer=dict(arm=arm,**spec,copied=copied),
                   params=sum(p.numel() for p in net.parameters()),
                   trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
                   seed_state=rng(), generation_batch=design['generation_batch'])
    write_json(dest/'run.json',metadata)
    write_json(dest/'initial.json',dict(before=before,after=after,copied=copied))
    net.cuda()
    torch.cuda.reset_peak_memory_stats()
    bs = cfg.batch_size
    active = [(k,p) for k,p in net.named_parameters() if p.requires_grad]
    if 'inherited_lr' in spec:
        assert spec['encoder'] and spec['decoder'] and spec['cnn'] == 'B'
        groups = [{'params':[p for k,p in active if k not in copied], 'lr':cfg.lr},
                  {'params':[p for k,p in active if k in copied], 'lr':spec['inherited_lr']}]
    else:
        groups = [p for k,p in active]
    opt = torch.optim.AdamW(groups,lr=cfg.lr,weight_decay=cfg.weight_decay,fused=True)
    sched = torch.optim.lr_scheduler.StepLR(opt,cfg.scheduler_step,cfg.scheduler_gamma)
    progress = dict(epoch=0,step=0,bad_epochs=0,best=None,best_epoch=None,seconds=0.)
    if (dest/'last.pt').exists():
        if not a.resume:
            raise FileExistsError(dest)
        ck = load_checkpoint(dest/'last.pt',net,opt,sched,restore_rng=True)
        if ck['metadata'] != dict(metadata,checkpoint_role='last') or ck['ingredient_vocabulary'] != vocab.metadata():
            raise ValueError('resume inputs changed')
        progress = ck['progress']
        del ck
    n = len(features)//2
    probe_start = timer()
    step = build_step(net,stats,cfg,features[:bs].clone(),
                                               {k:v[:bs].clone() for k,v in batch.items()},dest)
    init_s = timer()-probe_start
    print('Running',arm,seed,'probe',round(init_s,2),flush=True)
    previous = read_jsonl(dest/'epochs.jsonl')[:progress['epoch']] if progress['epoch'] else []
    if previous:
        write_jsonl(dest/'epochs.jsonl',previous)
    for e in range(progress['epoch'],cfg.epochs):
        if progress['bad_epochs'] >= cfg.patience:
            break
        torch.cuda.synchronize()
        start = timer()
        torch.cuda.reset_peak_memory_stats()
        net.train()
        # Warmup and model construction must never advance a paired run's RNG.
        seed_everything(seed+e*10000)
        state = rng()
        order, flips = schedule(n,seed,e)
        idx = order.cuda()
        aug = (order+n*flips).cuda()
        losses = []
        lr = opt.param_groups[0]['lr']
        for ii, jj in zip(idx.split(bs),aug.split(bs),strict=True):
            x = features.index_select(0,jj)
            b = {k:v.index_select(0,ii) for k,v in batch.items()}
            row = step(x,b,opt)
            losses.append(row)
        sched.step()
        values = torch.stack(losses).cpu()
        assert torch.isfinite(values).all() and len(values)==147
        train_s = timer()-start
        train_peak = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        preds, inference_s = infer(net,rgb,vocab,design['generation_batch'],cfg)
        scores = t.evaluate_records(truth,dict(zip(truth,preds,strict=True)))
        selection = t.selection_value(dict(structured=scores),cfg,stats)
        improve = t.is_better(selection,progress['best'],cfg.monitor,cfg.tolerance)
        progress.update(epoch=e+1,step=progress['step']+len(values),
                        bad_epochs=0 if improve else progress['bad_epochs']+1)
        if improve:
            progress.update(best=selection,best_epoch=e+1)
        progress['seconds'] += timer()-start
        record = dict(epoch=e+1,step=progress['step'],lr=lr,improved=improve,
                      inherited_lr=lr*spec.get('inherited_lr',cfg.lr)/cfg.lr,
                      selection=selection,totals=scores['totals'],bad_epochs=progress['bad_epochs'],
                      train_seconds=train_s, inference_seconds=inference_s, train_peak=train_peak,
                      eval_peak=torch.cuda.max_memory_allocated(), rng=state,order_sha256=digest(order),
                      flip_sha256=digest(flips),flip_count=int(flips.sum()),mean_parts_norm=values.mean(0).tolist())
        write_json(dest/'updates'/f'{e+1:02}.json',dict(columns=['ce','weight','total','grad_norm'],values=values.tolist()))
        for role in (['best','last'] if improve else ['last']):
            save_checkpoint(dest/(role+'.pt'),net,opt,sched,vocab=vocab,statistics=stats,
                            metadata=dict(metadata,checkpoint_role=role),step=progress['step'],progress=progress)
        record['wall_seconds'] = timer()-start
        append_log(dest/'epochs.jsonl',record)
        print(arm,seed,e+1,'F1 %.5f U %.3f norm %.4f'%tuple(selection[:3]),
              'best',progress['best_epoch'],'%.2fs'%record['wall_seconds'],flush=True)
    best,v2,ck = restore_supplement(dest/'best.pt','cuda')
    assert v2.metadata()==vocab.metadata() and ck['progress']['best_epoch']==progress['best_epoch']
    assert all(digest(v)==after['visual.features.'+k] for k,v in best.visual.features.state_dict().items())
    preds,elapsed = infer(best,rgb,v2,design['generation_batch'],cfg)
    structured = t.evaluate_records(truth,dict(zip(truth,preds,strict=True)))
    torch.testing.assert_close(torch.tensor(t.selection_value(dict(structured=structured),cfg,stats)),
                               torch.tensor(progress['best']), atol=1e-6, rtol=0.)
    ref = t.predict_hybrid(best,rgb[:8],v2,t.GenerationConfig(cfg.max_tokens,cfg.max_items))
    parity = dict(n=8, raw_ids_equal=sum(p['raw_token_ids']==q['raw_token_ids'] for p,q in zip(ref,preds)),
                  records_equal=sum(p['record']==q['record'] for p,q in zip(ref,preds)))
    write_json(dest/'predictions.json',[dict(id=i,**p) for i,p in zip(truth,preds,strict=True)])
    epochs = read_jsonl(dest/'epochs.jsonl')
    write_json(dest/'summary.json',dict(**progress,structured=structured,params=metadata['params'],
        trainable=metadata['trainable'],probe_s=init_s,best_rgb_seconds=elapsed,reference_check=parity,
        train_s=sum(r['train_seconds'] for r in epochs),wall_s=sum(r['wall_seconds'] for r in epochs),
        train_peak=max(r['train_peak'] for r in epochs),eval_peak=max(r['eval_peak'] for r in epochs),
        best_sha256=sha256(dest/'best.pt'),last_sha256=sha256(dest/'last.pt')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['out','caption','imagenet']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('../data'))
    p.add_argument('--config',type=Path,default=Path('configs/supp_transfer.json'))
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    if not a.resume and any(a.out.glob('T*/*/last.pt')):
        raise FileExistsError('existing training directory, use --resume or a fresh root')
    a.out.mkdir(parents=True,exist_ok=True)
    design=json.loads(a.config.read_text())
    cfg=t.load_train_config(design['base'])
    assert cfg.precision == 'bf16' and cfg.deterministic and cfg.model['frozen_backbone']
    assert not cfg.model.get('ingredient_prior') and cfg.loss_weights == [1,1,1] and not cfg.total_mse_fraction
    torch.set_num_threads(2)
    t.runtime(cfg.device,cfg.precision,cfg.deterministic)
    write_json(a.out/'environment.json',dict(**t.environment(),cuda=torch.version.cuda,
           bf16=torch.cuda.is_bf16_supported(),device=str(torch.cuda.get_device_properties(0))))
    bnet, inet = checked_source(a,design)
    hashes = {k:sha256(a.data/f'annotations/{k}.jsonl') for k in ('train','val')}
    hashes.update(caption=sha256(a.caption),imagenet=sha256(a.imagenet),design=sha256(a.config))
    start=timer()
    vocab,stats,batch,train_rgb,rgb,truth = load_data(a,cfg)
    images_s = timer()-start
    grids = {}
    cache_info = dict(input_s=images_s)
    for name,cnn in [('B',bnet.visual.features),('ImageNet',inet)]:
        start = timer()
        grids[name] = frozen_grids(cnn,train_rgb,cfg.batch_size)
        torch.cuda.synchronize()
        cache_info[name]=dict(seconds=timer()-start,bytes=grids[name].nbytes,sha256=digest(grids[name].view(torch.int16)))
        print(name,cache_info[name],flush=True)
    write_json(a.out/'cache.json',cache_info)
    del train_rgb
    for seed in design['seeds']:
        seed_everything(seed)
        snapshot = HybridB(len(vocab),replace(ModelConfig(**cfg.model),pretrained=False))
        snapshot.initialize_regression(stats)
        initial = signatures(snapshot)
        write_json(a.out/f'common_{seed}.json',initial)
        del snapshot
        for arm,spec in design['arms'].items():
            run(a,design,replace(cfg,seed=seed),arm,bnet,inet,grids[spec['cnn']],
                (vocab,stats,batch,rgb,truth),hashes,initial)
            gc.collect()
            torch.cuda.empty_cache()
        for arm in design['arms']:
            epochs=read_jsonl(a.out/arm/str(seed)/'epochs.jsonl')
            for e,row in enumerate(epochs):
                order,flips=schedule(2338,seed,e)
                assert row['order_sha256']==digest(order) and row['flip_sha256']==digest(flips)
        print('Verified all arms seed',seed,flush=True)


if __name__ == '__main__':
    main()
