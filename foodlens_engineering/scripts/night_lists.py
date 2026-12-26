"""Answer-free validation recipes. Use the same predicted count in all arms."""
import os
from pathlib import Path
import numpy as np
from foodlens.runtime import write_json, write_jsonl
from foodlens.schema import TOTAL_FIELDS
from scripts.loop_integrate import inputs
from scripts.loop_records import mix, output
from scripts.ensemble import sha


def policy(count, arm):
    active = count >= 4.5
    return dict(threshold=.16 if active and arm == 'threshold' else .18,
                minimum=.90 if active and arm == 'minimum' else .75, vote=.08)


def main(base, old, prior, out):
    names, ids, sources, blocks, quantity, _, hashes = inputs(base,old,prior)
    main = mix(blocks,[.15,.15,.30,.40])
    orig = mix(blocks,[.5,.5,0.,0.])['totals']
    diff = quantity['totals']
    main['totals'] = .35*orig+.65*diff
    out.mkdir(exist_ok=False)
    count = main['count']
    reference = output(names,main,ids,sources,policy(0,'base'))
    for arm in ['base','threshold','minimum','original','paired']:
        arr = dict(main)
        if arm in ('original','paired'):
            arr['totals'] = orig if arm == 'original' else diff
        allrows = output(names,arr,ids,sources,policy(5,arm))
        if arm in ('threshold','minimum'):
            allrows = [r if c>=4.5 else base for r,c,base in zip(allrows,count,reference,strict=True)]
            for a,b in zip(allrows,reference,strict=True):
                assert all(a['record'][k]==b['record'][k] for k in TOTAL_FIELDS)
        else:
            assert all(a['record']['items']==b['record']['items'] for a,b in zip(allrows,reference,strict=True))
        write_jsonl(out/f'{arm}.jsonl',allrows)
    assert sha(out/'base.jsonl')==sha(old/'recipes2/base_recall.jsonl')
    write_json(out/'protocol.json',dict(inputs=hashes,eligible=int((count>=4.5).sum()),
        count='main',outputs={p.name:sha(p) for p in out.glob('*.jsonl')}))


if __name__=='__main__':
    main(*(Path(os.environ[k]) for k in ('X','L0','R')),Path(os.environ['OUT'])/'lists')
