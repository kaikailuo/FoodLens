"""Ingredient-only ablation with fixed 32% auxiliary contribution from the standard recipe."""
from pathlib import Path
import os,json,numpy as np
from scripts.loop_integrate import inputs
from scripts.loop_records import mix,output
from foodlens.runtime import write_jsonl

def main():
    out,x,l,r=[Path(os.environ[k]) for k in ('OUT','X','L0','R')]
    names,ids,sources,blocks,q,_,_=inputs(x,l,r)
    main=mix(blocks,[.15,.15,.30,.40])
    main['totals']=.35*mix(blocks,[.5,.5,0,0])['totals']+.65*q['totals']
    for name in ['plain','weighted']:
        folder=out/('ing-'+name)
        p=json.loads((folder/'presence.json').read_text())
        assert p['ids']==ids and json.loads((folder/'protocol.json').read_text())['vocabulary']==names
        arr=dict(main,presence=.68*main['presence']+.32*np.array(p['presence']))
        assert np.isfinite(arr['presence']).all()
        write_jsonl(out/f'lists/{name}.jsonl',output(names,arr,ids,sources,dict(threshold=.18,minimum=.75,vote=.08)))

if __name__=='__main__':
    main()
