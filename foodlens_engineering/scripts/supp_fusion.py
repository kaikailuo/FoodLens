"""Validation-only food and total ablations. Prediction never reads annotation files."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from foodlens.runtime import write_json, write_jsonl
from foodlens.schema import TOTAL_FIELDS
from scripts.ensemble import sha
from scripts.loop_integrate import inputs, read
from scripts.loop_records import mix, output
from scripts.rgb_nutrition import support

# Preserve the brief's numbering; the last four pairs complete the powerset.
COMBINATIONS = ['1', '2', '3', '4', '12', '34', '123', '124', '134', '234', '1234',
                '13', '14', '23', '24']
SOURCES = 'CDEFH'
B_GROUPS = {'B0': '', 'B1': 'H', **{f'B2_{x}': x for x in 'CDEF'}, 'B3': 'CDEF',
            **{f'B4_{x}': x + 'H' for x in 'CDEF'}, 'B5': SOURCES}
FIXED = '0.175 V1 + 0.175 V2 + 0.65 QuantityNet'


def weights(branches, original):
    if not branches or set(branches) - set('1234') or len(branches) != len(set(branches)):
        raise ValueError('invalid branch selection')
    w = [v if str(i) in branches else 0.0 for i, v in enumerate(original, 1)]
    return [v / sum(w) for v in w]


def policy(config, sources, count=True, vote=True, portion=True):
    return dict(threshold=config['threshold'], shrink=config['shrink'],
                minimum=config['minimum'] if count else 0.,
                vote=config['vote'] if sources and vote else 0.,
                portion=config['portion'] if sources and portion else 0.)


def predict(names, arr, ids, sources, rule, threshold_only=False):
    if not sources and (rule['vote'] or rule['portion']):
        raise ValueError('no generators means both coefficients must be zero')
    predictions = output(names, arr, ids, sources, rule)
    if threshold_only:
        # loop_records.choose always keeps a top-1. The threshold-only screen
        # instead allows an empty list and the scorer retains its denominator.
        for i, row in enumerate(predictions):
            if len(row['record']['items']) != 1:
                continue
            p = arr['presence'][i]
            scores = (1. - rule['vote']) * p
            if rule['vote']:
                votes = support([s[ids[i]] for s in sources])
                scores += rule['vote'] * np.asarray([len(votes.get(n, [])) / len(sources) for n in names])
            if scores.max() < rule['threshold']:
                row['record']['items'] = []
    return predictions


class Replay:
    def __init__(self, args):
        self.out = args.out
        (self.names, self.ids, source_rows, self.blocks, self.quantity, _, hashes) = inputs(
            args.base, args.loop, args.previous)
        self.generators = dict(zip(SOURCES, source_rows, strict=True))
        lock = read(args.loop / 'recipes2/protocol.json')
        self.cfg = read(args.config)['meal']
        if (hashes != lock['inputs'] or len(self.ids) != 414 or len(self.names) != 151
                or any(self.cfg[k] != lock[k] for k in ('head_weights', 'total_weights'))):
            raise ValueError('locked recipe or input changed')
        self.gold = sha(args.loop / 'recipes2/base_recall.jsonl')
        if self.gold != lock['outputs']['base_recall.jsonl']:
            raise ValueError('reference output changed')
        a, b = self.cfg['total_weights']
        self.fixed = a * mix(self.blocks[:2], [.5, .5])['totals'] + b * self.quantity['totals']
        self.plans = {}
        self.out.joinpath('predictions').mkdir(parents=True, exist_ok=True)
        gen_stats = {}
        for key, source in self.generators.items():
            gen_stats[key] = dict(n=len(source), status=dict(Counter(r.get('status','ok') for r in source.values())),
                                  truncated=sum(bool(r.get('truncated')) for r in source.values()),
                                  empty_or_no_usable_vote=sum(not support([r]) for r in source.values()))
        self.inputs = dict(sha256=hashes, source_names=list(SOURCES), sources=gen_stats,
                           config=self.cfg, samples=len(self.ids), historical_output_sha256=self.gold,
                           vocabulary=self.names)
        self.locations = (args.base, args.loop, args.previous)

    def save(self, label, branches, sources='', *, count=True, vote=True, portion=True,
             denominator=None, arr=None, totals=None, total_note=FIXED, details=None):
        if label in self.plans or len(set(sources)) != len(sources):
            raise ValueError('duplicate candidate/source')
        w = weights(branches, self.cfg['head_weights']) if arr is None else None
        group = mix(self.blocks, w) if arr is None else dict(arr)
        group['totals'] = self.fixed if totals is None else totals
        rule = policy(self.cfg, sources, count, vote, portion)
        selected = [self.generators[k] for k in sources]
        if denominator is not None:
            if not len(selected) <= denominator <= 5:
                raise ValueError('invalid vote denominator')
            # Missing slots have no votes and do not contribute to the mass median.
            selected += [{k: dict(status='abstain') for k in self.ids}] * (denominator - len(selected))
        predictions = predict(self.names, group, self.ids, selected, rule, threshold_only=not count)
        path = self.out / 'predictions' / f'{label}.jsonl'
        tmp = path.with_suffix('.jsonl.tmp')
        write_jsonl(tmp, predictions)
        if path.exists() and sha(tmp) != sha(path):
            raise ValueError(f'refusing to change an existing prediction: {label}')
        tmp.replace(path)
        count_mode = ('threshold only, empty allowed' if not count else
                      'selected PortionNet counts only, weights renormalized' if 'count' in group else
                      'sum of selected visual probabilities before voting')
        self.plans[label] = dict(visual=branches, weights=w, sources=sources, denominator=len(selected),
                                 count_mode=count_mode, totals=total_note, rule=rule,
                                 empty=sum(not r['record']['items'] for r in predictions),
                                 sha256=sha(path), details=details)
        return predictions

    def run(self):
        orig = self.save('S0', '1234', SOURCES)
        if self.plans['S0']['sha256'] != self.gold:
            raise ValueError('archived baseline could not be reproduced')
        print('S0 exact validation replay', self.gold, flush=True)
        self.save('S1', '1234')
        s2 = self.save('S2', '4')
        s3 = self.save('S3', '4', totals=self.quantity['totals'], total_note='QuantityNet')
        if any(x['record']['items'] != y['record']['items'] or
               any(x['record'][k] != z['record'][k] for k in TOTAL_FIELDS)
               for x,y,z in zip(s2,s3,orig,strict=True)):
            raise ValueError('S2/S3 treatment changed other outputs')
        for i, branches in enumerate(COMBINATIONS, 1):
            for mode, sources, count in [('pure','',False), ('five',SOURCES,False),
                                         ('visual','',True), ('system',SOURCES,True)]:
                self.save(f'A{i}_{mode}', branches, sources, count=count)
        for family, branches in [('Full','1234'), ('V4','4')]:
            for label, sources in B_GROUPS.items():
                self.save(f'{family}_{label}', branches, sources)
                if 0 < len(sources) < 5:
                    self.save(f'{family}_{label}_div5', branches, sources, denominator=5)
            for i, (vote, portion) in enumerate([(False,False),(True,False),(False,True),(True,True)]):
                self.save(f'{family}_C{i}', branches, SOURCES if i else '', vote=vote, portion=portion)
        for group in [('Full_B5','Full_C3','A11_system','S0'), ('Full_B0','Full_C0','A11_visual','S1'),
                      ('V4_B0','V4_C0','A4_visual','S2'), ('V4_B5','V4_C3','A4_system')]:
            if len({self.plans[x]['sha256'] for x in group}) != 1:
                raise ValueError(f'expected identical arms {group}')
        write_json(self.out / 'protocol.json', dict(inputs=self.inputs, candidates=self.plans))
        print(len(self.plans), 'validation ablations saved', flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('base','loop','previous','out'):
        p.add_argument('--'+key, required=True, type=Path)
    p.add_argument('--config', type=Path, default=Path('configs/loop/formal.json'))
    return p


if __name__ == '__main__':
    Replay(parser().parse_args()).run()
