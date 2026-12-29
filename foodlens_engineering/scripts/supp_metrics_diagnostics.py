"""Evaluation-only breakdowns. No labels are used to produce or select predictions."""
from collections import Counter
from math import isclose

from foodlens.schema import canonical_items, validate_record
from foodlens.metrics import evaluate_records


def stratify(arm, truth, pred):
    """Describe complexity of plated meals using target count only after inference."""
    for label, lo, hi in [('1',1,1),('2-4',2,4),('5+',5,float('inf'))]:
        target = {i:r for i,r in truth.items() if lo <= len(r['items']) <= hi}
        if not target:
            continue
        metrics = evaluate_records(target, {i:pred[i] for i in target if i in pred}, _include_subset=False)
        yield dict(arm=arm, true_items=label, images=len(target),
                   tp=metrics['tp'], fp=metrics['fp'], fn=metrics['fn'],
                   name_micro_f1=metrics['name_micro_f1'], weight_union_mae=metrics['weight_union']['mae'],
                   kcal_mae=metrics['totals']['total_calories_kcal']['mae'],
                   kcal_mse=metrics['totals']['total_calories_kcal']['mse'])


def weights(record):
    return {x['name']:x['weight_g'] for x in canonical_items(record['items'])}


def decompose(arm, ref, truth, preds, results):
    """Exact additive accounting of changes in ingredient union MAE.

    The denominator is the *candidate* union size for all six numerator terms.
    A seventh term isolates the change in the union denominator itself.
    """
    keys = ['kept_tp','kept_fp','added_tp','added_fp','removed_tp','removed_fp']
    events, delta = Counter(), Counter()
    changed_sets = changed_weights = 0
    for key,target in truth.items():
        g = weights(target)
        a,b = [weights(preds[name][key]['record']) for name in (arm,ref)]
        changed_sets += a.keys() != b.keys()
        changed_weights += any(a[x] != b[x] for x in a.keys() & b.keys())
        for x in sorted(a.keys() | b.keys()):
            action = 'added' if x not in b else 'removed' if x not in a else 'kept'
            kind = action + ('_tp' if x in g else '_fp')
            events[kind] += 1
            delta[kind] += abs(a.get(x,0)-g.get(x,0)) - abs(b.get(x,0)-g.get(x,0))
    new, old = results[arm], results[ref]
    n = new['weight_union_n']
    components = {k+'_g': delta[k]/n for k in keys}
    components['denominator_g'] = old['weight_union_mae']*(old['weight_union_n']/n-1)
    difference = new['weight_union_mae']-old['weight_union_mae']
    if not isclose(sum(components.values()), difference, abs_tol=1e-10):
        raise ValueError(f'Union decomposition check failed: {arm} vs {ref}')
    return dict(arm=arm, vs=ref, images=len(truth), changed_sets=changed_sets,
                changed_weights_on_shared_items=changed_weights, delta_union_mae=difference,
                **{k+'_n':events[k] for k in keys}, **components)


def diagnostics(truth, preds, results):
    strata, components = [], []
    eligible = set()
    for arm,pred in preds.items():
        strata.extend(stratify(arm,truth,pred))
        # The structural evaluation always keeps all IDs. This optional identity is
        # defined only for policies returning valid, fully assembled records.
        if pred.keys()==truth.keys() and all('raw' not in row and not row.get('failures')
                        and not validate_record(row.get('record')) for row in pred.values()):
            eligible.add(arm)
    for arm in sorted(eligible):
        if arm.startswith('S'):
            bases = ['S0'] + (['S3'] if arm.startswith('S4_') else [])
        elif arm.startswith(('Full_C','V4_C')):
            prefix = arm.split('_')[0]
            bases = [prefix+'_C0'] + ([prefix+'_C1',prefix+'_C2'] if arm.endswith('3') else [])
        elif arm.startswith(('Full_B','V4_B')):
            bases = [arm.split('_')[0]+'_B0']
        else:
            continue
        for ref in bases:
            if arm != ref and ref in eligible:
                components.append(decompose(arm,ref,truth,preds,results))
    return strata,components
