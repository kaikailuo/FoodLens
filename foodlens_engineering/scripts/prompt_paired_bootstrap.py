"""Stage1–4 evaluator-based sufficient statistics, unchanged; reusable population size."""
import numpy as np
from foodlens.metrics import evaluate_records
from foodlens.schema import TOTAL_FIELDS

def contributions(truth, predictions, ids):
    output=[]
    for sid in ids:
        result=evaluate_records({sid:truth[sid]},{sid:predictions[sid]},_include_subset=False)
        output.append([result['tp'],result['fp'],result['fn'],result['name_macro_f1'],*[result['totals'][k]['mae'] for k in TOTAL_FIELDS]])
    return np.asarray(output,dtype=np.float64)


def aggregate(sums,n):
    sums=np.asarray(sums);tp,fp,fn=sums[...,0],sums[...,1],sums[...,2]
    denominator=2*tp+fp+fn
    f1=np.divide(2*tp,denominator,out=np.ones_like(tp),where=denominator!=0)
    precision=np.divide(tp,tp+fp,out=np.where(fn==0,1.,0.),where=(tp+fp)!=0)
    recall=np.divide(tp,tp+fn,out=np.ones_like(tp),where=(tp+fn)!=0)
    return np.stack([f1,sums[...,3]/n,*[sums[...,i]/n for i in range(4,9)],precision,recall],axis=-1)


def metric_vector(result):
    return np.array([result['name_micro_f1'],result['name_macro_f1'],*[result['totals'][k]['mae'] for k in TOTAL_FIELDS],result['name_micro_precision'],result['name_micro_recall']])


def validate_against_literal_evaluation(truth,predictions,ids,stats):
    n=len(ids);rng=np.random.default_rng(7)
    # Duplicated IDs must keep multiplicity. Synthetic occurrence keys avoid dict collapsing.
    draws=[np.arange(n),np.zeros(n,dtype=int),rng.integers(0,n,n)]
    for draw in draws:
        sampled_truth={str(i):truth[ids[int(index)]] for i,index in enumerate(draw)}
        sampled_prediction={str(i):predictions[ids[int(index)]] for i,index in enumerate(draw)}
        reference=evaluate_records(sampled_truth,sampled_prediction,_include_subset=False)
        np.testing.assert_allclose(aggregate(stats[draw].sum(axis=0),n),metric_vector(reference),atol=1e-12,rtol=1e-12)
