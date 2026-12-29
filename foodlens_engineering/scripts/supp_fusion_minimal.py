"""Reproduce the S3 validation JSON with the two required score caches alone."""
import argparse
import json
from pathlib import Path

import numpy as np
from foodlens.runtime import write_jsonl
from scripts.ensemble import indexed, sha
from scripts.loop_records import block, output

# Validation inputs sealed by the original loop-20261223/recipes2 protocol.
LOCK = {
    'manifest': '0ff20634dda9a31e20942845fa798b2e109e645bde2eee6abe0f7711221930d9',
    'vocabulary_protocol': 'cf6bf3353780187b32d5f4ad89ac12123af0fa82b696e6ae93affadf42184a15',
    'portion': 'ac746defef43efbc323d42eea1822eaba568aec6f69cbefb0bf51ddcfcbd9202',
    'quantity': 'a801cea54f5f54d523edd088e28462ec8a312d9aa4744f44822b3b6cae33279c',
}


def generate(manifest, portion, quantity):
    files = dict(manifest=manifest, vocabulary_protocol=portion/'protocol.json',
                 portion=portion/'neural_scores.json', quantity=quantity)
    if any(sha(p) != LOCK[k] for k,p in files.items()):
        raise ValueError('validation cache changed')
    rgb = indexed(manifest)
    if any(set(row) != {'id','image'} for row in rgb.values()) or len(rgb) != 414:
        raise ValueError('wrong validation manifest')
    names, arr = block(portion, list(rgb))
    data = json.loads(quantity.read_text(encoding='utf-8'))
    if data['ids'] != list(rgb) or 'count' not in arr:
        raise ValueError('ID alignment or PortionNet count missing')
    arr['totals'] = np.asarray(data['totals'],dtype=float)
    if arr['totals'].shape != (414,5) or not np.isfinite(arr['totals']).all():
        raise ValueError('invalid total predictions')
    return output(names,arr,list(rgb),[],dict(threshold=.18,minimum=.75,
                                              shrink=.45,vote=0.,portion=0.))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('manifest','portion','quantity','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = generate(args.manifest,args.portion,args.quantity)
    write_jsonl(args.out,rows)
    print('S3',len(rows),sha(args.out))
