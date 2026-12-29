"""Consolidate validation prediction manifests, preserving deliberate duplicate arms."""
import argparse
import csv
import json
from pathlib import Path

from scripts.ensemble import indexed, sha
from scripts.loop_integrate import read


def build(folder):
    complete = {}
    for source in ('protocol.json','heads.json','view_swap.json','transfer_vote.json','encoder_match/predictions.json'):
        path = folder / source
        if not path.is_file():
            continue
        raw = read(path)
        models = raw if source.startswith('encoder_match/') else raw['candidates']
        for arm,meta in models.items():
            if arm in complete:
                raise ValueError(f'duplicate ablation key {arm}')
            complete[arm] = dict(protocol=source, **meta)
    ids = list(indexed(folder/'predictions/S0.jsonl'))
    by_hash = {}
    rows = []
    for arm, meta in sorted(complete.items()):
        path = folder/'predictions'/f'{arm}.jsonl'
        signature = sha(path)
        if signature != meta['sha256'] or list(indexed(path)) != ids or len(ids) != 414:
            raise ValueError(f'changed predictions {path}')
        row = dict(arm=arm, samples=len(ids), **meta)
        row.update(row.pop('rule'))
        for field in ('weights','details'):
            row[field] = json.dumps(row[field], ensure_ascii=False, separators=(',',':'))
        row['same_predictions_as'] = by_hash.get(signature,'')
        by_hash.setdefault(signature,arm)
        rows.append(row)
    dest = folder/'candidates.csv'
    with dest.with_suffix('.tmp').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    dest.with_suffix('.tmp').replace(dest)
    encoder_rows = []
    for arm,entry in sorted(complete.items()):
        if not arm.startswith('Enc_') or arm.endswith('_avg'):
            continue
        meta = entry['details']
        trial = {k:v for k,v in meta.items() if k not in ('history','max_abs_reload_diff','replayed_from')}
        trial.update(arm=arm, max_abs_reload_diff=max(meta['max_abs_reload_diff']),
                     replayed_from='+'.join(meta['replayed_from']))
        encoder_rows.append(trial)
    if encoder_rows:
        with (folder/'encoder_match/runs.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(encoder_rows[0]))
            w.writeheader()
            w.writerows(encoder_rows)
    print(f'Validated {len(rows)} fusion policies, {len(by_hash)} distinct files, {len(ids)} IDs each')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    build(p.parse_args().folder)
