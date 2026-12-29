"""Validation-only scoring and paired circular block bootstrap for FoodLens supplements.

From foodlens_engineering run python -m scripts.supp_metrics <run directory>.
With only NumPy installed, python supp_metrics.py <run> --verify replays the
shipped per-image statistics without a FoodLens checkout or annotations.
Text reports can be cached incrementally. The cache key includes the complete
validation file, prediction bytes and the metric sources, including the tokenizer.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import statistics

import numpy as np

TEXT = ('BLEU-4', 'METEOR', 'ROUGE-L', 'CIDEr-D')
MEALS = ('weight', 'kcal', 'protein', 'fat', 'carbohydrate')
SEEDS = ('42', '2027', '3407')
COUNT = ('tp', 'fp', 'fn', 'missing_predictions', 'parse_failed', 'schema_failed',
         'inference_failed')
RATES = ('name_macro_f1', 'json_valid_rate', 'schema_valid_rate', 'truncation_rate',
         'empty_record_rate', 'all_zero_record_rate')
COUNTS_FROM_RATES = dict(truncated='truncation_rate', empty_records='empty_record_rate',
                         all_zero_records='all_zero_record_rate')
SCORES = ('name_micro_precision', 'name_micro_recall', 'name_micro_f1')
WEIGHTS = ('weight_matched', 'weight_union')
ERRORS = ('mae', 'mse')
TRANSFER_PAIRS = (('T1','T0'), ('T2','T1'), ('T3','T1'), ('T4','T2'), ('T4','T1'),
                  ('T4','T0'), ('T1','T5'), ('T4','T5'), ('T4','T3'), ('T3','T2'),
                  ('T6','T4'), ('T6','T1'), ('T6','T2'))


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def save_csv(path, rows, columns=None):
    if columns is None:
        columns = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def read_truth(path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    truth = {r['dish_id']: r['target'] for r in rows}
    if len(truth) != 414 or len(rows) != 414 or any(r['split'] != 'val' for r in rows):
        raise ValueError('Expected the original 414 validation samples, each ID once')
    return truth


def read_predictions(path):
    if path.suffix == '.jsonl':
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    else:
        rows = json.loads(path.read_text(encoding='utf-8'))
    pred = {}
    for row in rows:
        key = row['id']
        if not isinstance(key, str) or not key.strip() or key in pred:
            raise ValueError(f'Duplicate or invalid ID in {path}')
        pred[key] = row
    return pred


def discover(root):
    files = {}
    def register(arm, path):
        if arm in files:
            raise ValueError(f'Duplicate experiment {arm}')
        files[arm] = path
    for path in sorted((root/'fusion/predictions').glob('*.json*')):
        if path.suffix in ('.json', '.jsonl'):
            register(path.stem, path)
    for path in sorted((root/'transfer').glob('T*/*/predictions.json*')):
        if path.suffix in ('.json', '.jsonl'):
            register(path.parents[1].name+'_'+path.parent.name, path)
    # The direct full-validation RGB recheck is a separate pipeline from cache replay.
    for key in ('S3','S4_123'):
        path = root/'fresh_rgb'/(key+'.jsonl')
        if path.exists():
            register(key+'_rgb',path)
    if not files:
        raise ValueError(f'No prediction files under {root}')
    return files


def circular_draws(n, repeats=5000, block=10, seed=42):
    """Row 0 is the observed full sample. All other rows are multiplicities."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(repeats, (n + block - 1)//block, 1))
    indices = ((starts + np.arange(block)) % n).reshape(repeats, -1)[:, :n]
    weights = np.zeros((1 + repeats, n), dtype=np.float64)
    weights[0] = 1
    np.add.at(weights[1:], (np.arange(repeats)[:, None], indices), 1)
    return weights


def flatten(m):
    from foodlens.schema import TOTAL_FIELDS
    values = dict(samples=m['samples'])
    for key in (*SCORES, 'name_macro_f1', *COUNT, *RATES, 'prediction_coverage'):
        values[key] = m[key]
    for key, rate in COUNTS_FROM_RATES.items():
        values[key] = round(m[rate]*m['samples'])
    for name, record in ([(k, m[k]) for k in WEIGHTS] +
                         list(zip(MEALS, (m['totals'][k] for k in TOTAL_FIELDS), strict=True))):
        for error in ERRORS:
            values[f'{name}_{error}'] = record[error]
        if name in WEIGHTS:
            values[name+'_n'] = record['count']
    return values


def sufficient_stats(truth, pred):
    """Preserve official handling of invalid weights, malformed and missing records."""
    from foodlens.metrics import evaluate_records
    from foodlens.schema import TOTAL_FIELDS
    extra = pred.keys() - truth.keys()
    if extra:
        raise ValueError(f'{len(extra)} unexpected prediction IDs')
    result = evaluate_records(truth, pred, _include_subset=False)
    stats = []
    for key, record in truth.items():
        single = {key: pred[key]} if key in pred else {}
        m = evaluate_records({key: record}, single, _include_subset=False)
        row = {k: m[k] for k in COUNT + RATES}
        for k in WEIGHTS:
            row[k+'_n'] = n = m[k]['count']
            for mode in ERRORS:
                row[k+'_sum_'+mode] = n*(m[k][mode] or 0.)
        for name, k in zip(MEALS, TOTAL_FIELDS, strict=True):
            for mode in ERRORS:
                row[name+'_'+mode] = m['totals'][k][mode]
        stats.append(row)
    return flatten(result), stats


def resample(stats, weights, text=None):
    """Recompute corpus counts before ratios. Matched/union errors are item-weighted."""
    data = np.array([list(r.values()) for r in stats], dtype=float)
    totals = dict(zip(stats[0], (weights @ data).T, strict=True))
    n = weights.sum(axis=1)
    tp, fp, fn = (totals[k] for k in ('tp', 'fp', 'fn'))
    def ratio(x, y, default):
        return np.divide(x, y, out=np.broadcast_to(default, x.shape).astype(float, copy=True), where=y!=0)
    out = {k: totals[k] for k in COUNT}
    out['name_micro_precision'] = ratio(tp, tp+fp, fn==0)
    out['name_micro_recall'] = ratio(tp, tp+fn, 1.)
    out['name_micro_f1'] = ratio(2*tp, 2*tp+fp+fn, 1.)
    for k in RATES:
        out[k] = totals[k]/n
    for name, rate in COUNTS_FROM_RATES.items():
        out[name] = totals[rate]
    for k in WEIGHTS:
        out[k+'_n'] = c = totals[k+'_n']
        for mode in ERRORS:
            out[k+'_'+mode] = ratio(totals[k+'_sum_'+mode], c, np.nan)
    for k in MEALS:
        for mode in ERRORS:
            out[k+'_'+mode] = totals[k+'_'+mode]/n
    if text:
        # ROUGE-L and fixed-DF CIDEr-D are corpus means. BLEU and METEOR are not.
        for k in ('ROUGE-L','CIDEr-D'):
            out[k] = (weights @ np.array([r[k] for r in text])) / n
    return out


def text_job(args):
    from foodlens.caption_metrics import score_record_texts
    from foodlens.runtime import write_json
    arm, truth, path, key, dest = args
    result = score_record_texts(truth, read_predictions(path), metrics=TEXT)
    result['cache_key'] = key
    write_json(dest, result)
    return arm, result['scores']


def text_keys(arm):
    return bool(re.match(r'^(S\d|T\d|Enc_(?:dual|sig)_avg$|(?:Full|V4)_B[0153]$|A(?:1|2|3|4|5|6|11)_pure$)', arm))


def text_cache(root, files, truth, truth_hash, mode, jobs):
    source = Path(__file__).resolve().parents[1]/'foodlens'
    digest = sha256(truth_hash.encode())
    for name in ('caption_metrics.py','text.py','schema.py','meteor.py','third_party/ciderD_scorer.py'):
        digest.update((source/name).read_bytes())
    pending, dests, queued = [], {}, set()
    for arm, path in sorted(files.items(), key=lambda x: (x[0][0] not in 'ST', x[0])):
        key = sha256((digest.hexdigest()+file_hash(path)).encode()).hexdigest()
        dest = root/'metrics/text'/(key+'.json')
        if dest.is_file():
            if json.loads(dest.read_text(encoding='utf-8')).get('cache_key') != key:
                raise ValueError(f'Invalid text cache entry for {arm}')
        elif key not in queued and (mode=='all' or mode=='key' and text_keys(arm)):
            pending.append((arm, truth, path, key, dest))
            queued.add(key)
        dests[arm] = dest
    if pending:
        print(f'Computing {len(pending)} complete-JSON corpora on {jobs} CPU workers', flush=True)
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            for arm, scores in executor.map(text_job, pending):
                print(arm, scores, flush=True)
    return {arm: path for arm, path in dests.items() if path.is_file()}


def seed_groups(arms):
    grouped = {}
    for arm in sorted(arms):
        match = re.fullmatch(r'(T[^_]+|Full_B5T4|V4_B5T4)_(42|2027|3407)|(S4|V3|V4|V3_on4|V4_on2|Enc_dual|Enc_sig)_(42|123|777)', arm)
        if match:
            group = match.group(1) or match.group(3)
            grouped.setdefault(group, []).append(arm)
    return {k: v for k,v in grouped.items() if len(v) == 3}


def seed_summary(rows, reps):
    summary = []
    for group, names in seed_groups(rows).items():
        common = set.intersection(*(set(rows[k]) for k in names))
        for metric in sorted(common - {'arm'}):
            values = [rows[k][metric] for k in names]
            if any(v is None for v in values):
                continue
            summary.append(dict(arm=group, metric=metric, n_seeds=len(names),
                                mean=statistics.mean(values), std=statistics.stdev(values)))
        # Synchronized image draws across the seeds. This is not prediction averaging.
        keys = set.intersection(*(set(reps[k]) for k in names))
        reps[group+'_mean'] = {m: np.mean([reps[k][m] for k in names], axis=0) for m in keys}
    return summary


def contrasts(arms):
    pairs = set()
    def add(a, b):
        if a in arms and b in arms and a != b:
            pairs.add((a,b))
    for arm in arms:
        match = re.fullmatch(r'A(\d+)_(pure|five|visual|system)', arm)
        if match:
            number, mode = match.groups()
            add(arm, 'A11_'+mode)
            if mode in ('five','visual'):
                add(arm, 'A'+number+'_pure')
            if mode=='system':
                for base in ('five','visual'):
                    add(arm, 'A'+number+'_'+base)
        if arm.startswith('S'):
            add(arm,'S0')
        if arm.startswith('S4'):
            add(arm,'S3')
        if arm.endswith('_rgb'):
            add(arm,arm.removesuffix('_rgb'))
            add(arm,'S3_rgb')
        for prefix in ('Full_', 'V4_'):
            if arm.startswith(prefix+'B'):
                add(arm,prefix+'B0')
                add(arm,prefix+'B5')
                if arm.endswith('_div5'):
                    add(arm,arm.removesuffix('_div5'))
                if arm.startswith(prefix+'B5T4_'):
                    add(arm,prefix+'B3')
                scheme = '_div5' if arm.endswith('_div5') else ''
                if arm.startswith(prefix+'B2_'):
                    add(prefix+'B3'+scheme,arm)
                    add(arm.replace('B2_','B4_'),arm)
                if arm.startswith(prefix+'B4_'):
                    add(arm,prefix+'B1'+scheme)
            if arm.startswith(prefix+'C'):
                add(arm,prefix+'C0')
                add(prefix+'C3',arm)
    for mode in ('pure','five','visual','system'):
        for i,j in [(2,1),(4,3),(5,2),(6,3),(6,4),(6,5),(4,2),(4,5),(11,6)]:
            add(f'A{i}_{mode}', f'A{j}_{mode}')
    for a,b in [('S2','S1'),('S3','S1'),('S3','S2'),('S4_mean','S3')]:
        add(a,b)
    for seed in ('42','123','777','mean'):
        add('V4_'+seed, 'V3_'+seed)
        add('V4_'+seed,'S2')
        add('V3_'+seed,'A3_visual')
    for suffix in ('42','123','777','mean','avg'):
        # Equal stored checkpoints isolate inference views. Comparing training
        # settings at the same inference count answers the complementary question.
        original3 = 'A3_visual' if suffix=='avg' else 'V3_'+suffix
        original4 = 'A4_visual' if suffix=='avg' else 'V4_'+suffix
        change3, change4 = 'V3_on4_'+suffix, 'V4_on2_'+suffix
        for new,old in [(change3,original3),(change4,original4),
                        (original4,change3),(change4,original3)]:
            add(new,old)
        add('Enc_dual_'+suffix,'Enc_sig_'+suffix)
        for encoder in ('Enc_dual','Enc_sig'):
            add(encoder+'_'+suffix,'S2')
            add(encoder+'_'+suffix,encoder+'_avg')
    for seed in (*SEEDS,'mean'):
        for a,b in TRANSFER_PAIRS:
            add(a+'_'+seed, b+'_'+seed)
    return sorted(pairs)


def bootstrap(reps):
    output = []
    for arm, ref in contrasts(reps):
        current, base = reps[arm], reps[ref]
        for k in sorted(current.keys() & base.keys()):
            a,b = current[k],base[k]
            delta = a-b
            # Empty matched sets have no matched-error estimand. Keep the row
            # and avoid silently dropping any resample or substituting zero.
            if np.isfinite(delta).all():
                lo, hi = np.percentile(delta[1:],[2.5,97.5])
            elif k in ('weight_matched_mae','weight_matched_mse','weight_union_mae','weight_union_mse'):
                lo, hi = None, None
            else:
                raise ValueError(f'Undefined bootstrap contrast {arm} vs {ref}, {k}')
            point = [x[0] if np.isfinite(x[0]) else None for x in (a,b,delta)]
            output.append(dict(arm=arm, vs=ref, metric=k, value=point[0], baseline=point[1],
                               delta=point[2], lo95=lo, hi95=hi))
    return output


def run(args):
    from foodlens.metrics import evaluate_records
    from foodlens.runtime import write_json
    from scripts.supp_metrics_diagnostics import diagnostics
    root = args.root
    out = root/'metrics'
    out.mkdir(parents=True, exist_ok=True)
    truth = read_truth(args.val)
    truth_hash = file_hash(args.val)
    files = discover(root)
    if args.fusion_only:
        files = {arm:path for arm,path in files.items() if not arm.startswith('T')}
        if not files:
            raise ValueError('No fusion predictions available')
    if args.require_complete:
        required = {f'T{n}_{s}' for n in range(5) for s in SEEDS}
        required.update(['S0','S1','S2','S3','S4_42','S4_123','S4_777'])
        for arm in {k.rsplit('_',1)[0] for k in files if re.fullmatch(r'T[0-9]+_[0-9]+',k)}:
            required.update(f'{arm}_{s}' for s in SEEDS)
        if required - files.keys():
            raise ValueError(f'Missing candidates: {sorted(required-files.keys())}')
    text_paths = text_cache(root,files,truth,truth_hash,args.text,args.jobs)
    weights = circular_draws(len(truth))
    rows, reps, manifest, extras = {}, {}, {}, {}
    for arm, path in files.items():
        pred = read_predictions(path)
        row, stats = sufficient_stats(truth,pred)
        if arm.startswith(('S','Full_','V4_B','V4_C','T')):
            extras[arm] = pred
        manifest[arm] = dict(path=path.relative_to(root).as_posix(), sha256=file_hash(path),
                             missing_ids=sorted(truth.keys()-pred.keys()))
        text = None
        if arm.startswith('T'):
            summary_path = path.with_name('summary.json')
            if summary_path.is_file():
                trained = json.loads(summary_path.read_text(encoding='utf-8'))
                from_best = flatten(trained['structured'])
                for k,v in from_best.items():
                    if v is not None or row[k] is not None:
                        np.testing.assert_allclose(row[k],v,rtol=1e-10,atol=1e-10,err_msg=arm+' '+k)
                np.testing.assert_allclose([row['name_micro_f1'],row['weight_union_mae'],row['schema_valid_rate']],
                                           [trained['best'][i] for i in [0,1,3]],rtol=1e-10,atol=1e-10)
                manifest[arm]['best_epoch'] = trained['best_epoch']
                manifest[arm]['best_sha256'] = trained['best_sha256']
                manifest[arm]['best_validation_matches'] = True
            elif args.require_complete:
                raise ValueError(f'Missing completed-run summary for {arm}')
        if arm in text_paths:
            report = json.loads(text_paths[arm].read_text(encoding='utf-8'))
            manifest[arm]['text'] = text_paths[arm].relative_to(root).as_posix()
            manifest[arm]['text_sha256'] = file_hash(text_paths[arm])
            row.update(report['scores'])
            text = [report['per_sample'][k] for k in truth]
        rows[arm] = dict(arm=arm, **row)
        reps[arm] = resample(stats, weights, text)
        for k,d in reps[arm].items():
            value = np.nan if row[k] is None else row[k]
            np.testing.assert_allclose(d[0], value, rtol=1e-11, atol=1e-11, err_msg=arm+' '+k)
        folder = out/'by_image'
        folder.mkdir(exist_ok=True)
        save_csv(folder/(arm+'.csv'), [dict(i=i,id=k,**s) for i,(k,s) in enumerate(zip(truth,stats,strict=True))])
        manifest[arm]['by_image_sha256'] = file_hash(folder/(arm+'.csv'))
    strata, components = diagnostics(truth,extras,rows)
    save_csv(out/'strata.csv', strata)
    save_csv(out/'union_decomposition.csv', components)
    values = list(rows.values())
    summary = seed_summary(rows,reps)
    pairs = bootstrap(reps)
    save_csv(out/'results.csv', values)
    write_json(out/'results.json', values)
    save_csv(out/'seed_summary.csv', summary, 'arm metric n_seeds mean std'.split())
    save_csv(out/'bootstrap.csv', pairs, 'arm vs metric value baseline delta lo95 hi95'.split())
    write_json(out/'protocol.json', dict(
        split='val', n=len(truth), validation_sha256=truth_hash, candidates=manifest,
        draws=dict(repeats=5000, block_length=10, seed=42, rng='numpy.default_rng',
                   method='circular blocks on original val.jsonl order, truncate to 414; 2.5/97.5 percentiles',
                   contrast='arm - vs, same draws for both predictions and every seed',
                   micro='reaggregate TP, FP, FN per draw before computing the ratio',
                   uncertainty='fixed models only; no retraining, selection or multiple-testing correction'),
        aggregates='unweighted arithmetic mean and sample SD (ddof=1) across seeds; no ensembling',
        units='raw fractions; kcal for energy, grams for mass and nutrients; squared units for MSE',
        text='complete_json.v1 via score_record_texts; blank if not scored. CIs for ROUGE-L and fixed-DF CIDEr-D only. BLEU-4 and Java METEOR are corpus scores.',
        counts='missing, inference, parse, schema and truncation flags can overlap; malformed/missing predictions retain their IDs',
        zero_items='empty matched or union sets: error undefined, leave CI blank if any draw has zero items',
        by_image='weight_*_sum_mae and *_sum_mse store sums of absolute/squared errors, divide aggregate sums by aggregate *_n',
        strata='descriptive only, partition after inference using 1, 2-4, 5+ annotation items',
        union_decomposition='candidate minus baseline. Only fully valid fusion policies. Sum of six absolute-error numerator changes divided by candidate union count plus baseline MAE*(old_count/new_count - 1). Includes an explicit denominator term.',
        structured=evaluate_records(truth,{},_include_subset=False)['protocol']))
    print(f'{len(values)} candidates, {len(text_paths)} text reports, '
          f'{len(contrasts(reps))} paired contrasts, {len(pairs)} intervals',flush=True)


def verify(root):
    """Replay the shipped arrays. This is not a rerun of Java METEOR or model inference."""
    out = root/'metrics'
    def read_csv(name):
        with (out/name).open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))
    def check(a,b,label):
        if (b is None and a in (None,'')) or (a is None and not isinstance(b,str) and np.isnan(b)):
            return
        if isinstance(b,str):
            if a != b:
                raise ValueError(f'{label}: {a} != {b}')
        else:
            try:
                ok = np.isclose(float(a),float(b),atol=1e-9,rtol=1e-10)
            except (TypeError,ValueError):
                ok = False
            if not ok:
                raise ValueError(f'{label}: {a} != {b}')
    def compare_table(name, expected):
        for i,(stored,derived) in enumerate(zip(read_csv(name),expected,strict=True)):
            for k,v in derived.items():
                check(stored[k],v,f'{name}, row {i}, {k}')
    meta = json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    saved = json.loads((out/'results.json').read_text(encoding='utf-8'))
    rows = {r['arm']:r for r in saved}
    if len(rows)!=len(saved) or rows.keys()!=meta['candidates'].keys() or meta['n']!=414:
        raise ValueError('Inconsistent candidate list or sample count')
    w = circular_draws(meta['n'])
    reps, ids = {}, None
    for arm, entry in meta['candidates'].items():
        table = 'by_image/'+arm+'.csv'
        for f, key in ((out/table,'by_image_sha256'),(root/entry['path'],'sha256'),
                       (root/entry.get('text',''),'text_sha256')):
            if key in entry and f.is_file() and file_hash(f)!=entry[key]:
                raise ValueError(f'Hash mismatch: {f}')
        data = read_csv(table)
        keys = [r['id'] for r in data]
        if [int(r['i']) for r in data]!=list(range(414)) or len(set(keys))!=414 or (
                ids is not None and ids!=keys):
            raise ValueError(f'Wrong row count/order or duplicate IDs: {arm}')
        ids = keys
        stats = [{k:float(v) for k,v in r.items() if k not in ('i','id')} for r in data]
        text = None
        if 'text' in entry:
            corpus = json.loads((root/entry['text']).read_text(encoding='utf-8'))
            text = [corpus['per_sample'][k] for k in keys]
            for k,v in corpus['scores'].items():
                check(rows[arm][k],v,arm+' '+k)
        r = reps[arm] = resample(stats,w,text)
        for k,values in r.items():
            check(rows[arm][k],values[0],arm+' '+k)
        check(rows[arm]['samples'],len(keys),arm+' samples')
        check(rows[arm]['prediction_coverage'],1-r['missing_predictions'][0]/len(keys),arm+' coverage')
    compare_table('results.csv',saved)
    summary = seed_summary(rows,reps)
    compare_table('seed_summary.csv',summary)
    intervals = bootstrap(reps)
    compare_table('bootstrap.csv',intervals)
    print(f'Verified {len(rows)} candidates, {len(summary)} seed summaries, '
          f'{len(intervals)} intervals. No training, image or annotation files used.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--val', type=Path, default=Path('../data/annotations/val.jsonl'))
    parser.add_argument('--text', choices=['none','key','all'], default='key',
                        help='Compute missing text reports. Previously cached scores remain available.')
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--fusion-only', action='store_true', help='Score only cached visual policies')
    parser.add_argument('--verify', action='store_true', help='NumPy-only replay and consistency check')
    args = parser.parse_args()
    if args.verify:
        verify(args.root)
    else:
        run(args)
