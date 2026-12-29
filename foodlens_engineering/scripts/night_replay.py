"""Validation replay directly from saved normalization and image-only features."""
from pathlib import Path
import json,os,time,torch,sys
from scripts.loop_quantity import QuantityNet,estimate
from scripts.ensemble import indexed,sha
from foodlens.runtime import write_json


@torch.no_grad()
def main():
    out,x=(Path(os.environ[k]) for k in ('OUT','X'))
    rgb=x/'locked-rgb/nutrition-val.jsonl'
    images=indexed(rgb)
    assert all(set(r)=={'id','image'} for r in images.values())
    cache={}
    report={}
    extra='--extra' in sys.argv
    for base in (['quant3'] if extra else ['quant','rep']):
        for method in ['control','shuffle','difference']:
            run=out/f'{base}-{method}'
            protocol=json.loads((run/'protocol.json').read_text())
            replays=[]
            for seed in [*protocol['config']['seeds'][::2],*protocol['config']['seeds'][1::2]]:
                path=run/f'seed-{seed}.pt'
                assert sha(path)==protocol['checkpoints'][path.name]
                state=torch.load(path,map_location='cuda',weights_only=True)
                kinds=state['kinds']
                for k in kinds:
                    if k in cache:continue
                    f=x/'large'/f'{k}-nutrition-val.pt'
                    assert sha(f)==protocol['features']['0/'+f.name]
                    ck=torch.load(f,map_location='cpu',weights_only=True)
                    assert ck['ids']==list(images) and ck['protocol']['manifest_sha256']==sha(rgb)
                    cache[k]=(torch.cat((ck['global'],ck['mean']),-1),ck['grid'])
                feats=[]
                for j,(mean,sd) in enumerate(state['stats']):
                    arr=torch.cat([cache[k][j] for k in kinds],-1).cuda().float()
                    feats.append(((arr-mean)/sd).clamp(-8,8).half())
                model=QuantityNet(state['dims'],state['prior'],state['config']).cuda()
                model.load_state_dict(state['parameters'])
                model.eval()
                center,scale=state['targets']
                def run_once():
                    values=[]
                    for a,b in zip(*(v.split(64) for v in feats),strict=True):
                        p,*_=estimate(model,a.flatten(0,1).float(),b.flatten(0,1).float(),center,scale)
                        values.append((p*scale+center).clamp_min(0).unflatten(0,a.shape[:2]).mean(1))
                    return torch.cat(values)
                warm=run_once()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                for _ in range(10): pred=run_once()
                torch.cuda.synchronize()
                dt=time.perf_counter()-start
                assert torch.equal(warm,pred)
                key=f'{run.name}-{seed}'
                report[key]=dict(n=len(images),batch=64,warmup=1,passes=10,compute='fp32',cache='normalized GPU FP16',
                    encoders=kinds,ms_per_image=1000*dt/(10*len(images)),peak_bytes=torch.cuda.max_memory_allocated(),
                    seconds_train=state['history'][-1][-1],updates=1150,images_per_sec=46*(2338+25*32)/state['history'][-1][-1])
                replays.append(pred.cpu())
                import numpy as np
                np.save(run/f'pred-{seed}.npy',pred.cpu().numpy())
            saved=json.loads((run/'quantities.json').read_text())
            assert saved['ids']==list(images)
            diff=(torch.stack(replays).mean(0)[:,:5]-torch.tensor(saved['totals'])).abs().max().item()
            print(run.name,diff)
            assert diff<1e-4
            report[run.name]=dict(max_abs_diff=diff)
    write_json(out/('third-replay.json' if extra else 'quantity-replay.json'),report)


if __name__=='__main__':
    main()
