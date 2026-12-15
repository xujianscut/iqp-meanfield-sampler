"""Data and parameters as in the README. Writes only to the script directory."""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
import json
import csv
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

sys.path.insert(0, str(Path(ROOT) / "analysis"))
from f5lib import Exact
from iqp_io import gates

def fit_projection(features, q):
    moments = q @ features
    def objective(w):
        values = features @ w
        normalizer = logsumexp(values)
        probs = np.exp(values - normalizer)
        return normalizer - w @ moments, probs @ features - moments
    res = minimize(objective, np.zeros(features.shape[1]), method='L-BFGS-B',
                   jac=True, options={'maxiter':2000,'gtol':1e-10,'ftol':1e-15,'maxcor':30})
    r = features @ res.x
    return np.exp(r - logsumexp(r)), np.max(abs(res.jac))

def get_test():
    with open(Path(ROOT) / 'data/genomic/real805.hapt') as reader:
        raw = [line.split() for line in reader]
    ids = np.array([row[1].rsplit('_', 1)[0] for row in raw])
    unique = np.unique(ids)
    mask = np.isin(ids, np.random.default_rng(666).choice(unique, len(unique)//3, replace=False))
    test = np.loadtxt(Path(ROOT) / 'data/genomic/test_ind.csv', delimiter=',', dtype=int)
    assert np.array_equal(test,np.array([row[2:] for row, ok in zip(raw,mask) if ok], dtype=int))
    values, index, counts = np.unique(ids[mask], return_inverse=True, return_counts=True)
    assert np.all(counts==2)
    return test,index

def main():
    test,person = get_test()
    out = Path(__file__).parent
    source = json.loads((Path(ROOT) / 'analysis/f16_kl_trained.json').read_text())
    rows = []
    for n in (8,12,16):
        exact = Exact(n)
        z = 1. - 2*exact.B
        i,j = np.triu_indices(n,1)
        F = np.column_stack((z,z[:,i]*z[:,j]))
        scores = []
        for name, run in source.items():
            if run['n']!=n: continue
            meta = json.loads((Path(ROOT) / f'analysis/f5b/genomic_{name}.json').read_text())
            start = meta['offset']
            x = exact.idx(test[:,start:start+n])
            q = exact.iqp_probs(np.load(Path(ROOT) / f'analysis/f5b/params_genomic_{name}.npy'), gates(n,2))
            assert abs(-np.log2(q[x]).mean()-run['vs_data']['IQP']['NLL_test'])<1e-8
            b, error = fit_projection(F,q)
            assert error < 1e-6 and min(q)>0 and min(b)>0
            ratios = q[x]/b[x]
            row = dict(n=n, seed=run['seed'], offset=start, max_moment_error=error,
                       derivative_bits=(ratios.mean()-1)/np.log(2), D_BQ_bits=np.sum(b*np.log2(b/q)),
                       D_QB_bits=np.sum(q*np.log2(q/b)))
            paths = []
            for alpha in (.1,.25,.5,1.):
                value = np.log2(1. + alpha*(ratios-1))
                row[f'gain_{alpha}'] = value.mean()
                paths.append(np.bincount(person,weights=value)/2)
            scores.append(paths)
            rows.append(row)
            print(n,run['seed'],'resid %.2e'%error,'slope %.4f'%row['derivative_bits'],np.mean(paths,axis=1).round(5),flush=True)
        mean_scores = np.mean(scores,axis=0)
        avg = mean_scores.mean(1)
        se = mean_scores.std(1,ddof=1)/np.sqrt(mean_scores.shape[1])
        print('avg',n,avg.round(5),'95%',(avg-1.96*se).round(5),(avg+1.96*se).round(5),flush=True)
    with (out/'f21_pairwise_residual.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    with np.errstate(over='ignore', divide='ignore',invalid='ignore'):
        main()
