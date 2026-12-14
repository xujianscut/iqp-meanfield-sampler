"""F10: MMD^2 between public trained IQP models and the training-free mean-field sampler, exact moments on both sides
(Monte Carlo over z_S with common random numbers when |S| > KMAX_EXACT).
MMD^2_sigma = E_{S ~ Bern(a_sigma)^n}[(mu_Q(S) - mu_C(S))^2] (iqpopt convention; S = empty contributes 0), averaged over sigmas.
Baseline: product of the IQP's exact single-bit marginals (no correlations)."""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys, json, itertools, numpy as np
sys.path.insert(0, ROOT + "/analysis")
from iqp_io import load, CFG
SIG = {"genomic-805": [10.0187221, 7.70050841, 4.26859077], "dwave": [7.76208735, 6.1514226, 3.92810387],
       "MNIST": [9.88685997, 7.39053449, 3.38969025], "scale_free": [11.16914648, 8.3480109, 3.82475343]}
KMAX_EXACT = 14; MC = 8192; NOPS = 2000
def split(th, n):
    T = np.zeros((n, n)); iu = np.triu_indices(n, 1)
    assert len(th) == n + len(iu[0]); T[iu] = th[n:]; T = T + T.T; return np.asarray(th[:n]), T
# check that triu order == itertools.combinations order used by gates()
_iu = np.triu_indices(5, 1); assert list(zip(*_iu)) == list(itertools.combinations(range(5), 2))
def mom(S, t1, T, rng):
    k = len(S); out = np.ones(T.shape[0], bool); out[S] = False
    Z = (1 - 2 * ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1)) if k <= KMAX_EXACT else rng.choice([-1, 1], (MC, k))
    q = np.cos(2 * Z @ t1[S]) * np.prod(np.cos(2 * Z @ T[np.ix_(S, out)]), axis=1)
    inner = np.prod(np.cos(2 * Z @ T[np.ix_(S, S)]), axis=1)
    mq, mc, d = q.mean(), (q * inner).mean(), (q * (1 - inner)).mean()
    return mq, mc, d, 4 * np.sum(np.triu(T[np.ix_(S, S)], 1) ** 2)
res = {}
SIG = {d: [float(x) for x in range(4, 16)] for d in ["genomic-805", "MNIST"]}
for ds, sig in SIG.items():
    n, w = CFG[ds]; th = np.asarray(load(f"IqpSimulator_{ds}")); t1, T = split(th, n); rng = np.random.default_rng(0)
    # exact single-bit IQP moments -> product baseline moment = prod_i mu_Q({i})
    mu1 = np.array([np.cos(2 * t1[i]) * np.prod(np.cos(2 * np.delete(T[i], i))) for i in range(n)])
    pr = {"pair_rms_sqrt_n": float(np.sqrt(np.mean(T[np.triu_indices(n, 1)] ** 2) * n)), "max_abs_pair": float(np.abs(T).max())}
    for s in sig:
        a = (1 - np.exp(-1 / (2 * s ** 2))) / 2; dC, dP, bnd, ks = [], [], [], []
        for _ in range(NOPS):
            S = np.flatnonzero(rng.random(n) < a)
            if len(S) == 0: dC.append(0.); dP.append(0.); bnd.append(0.); ks.append(0); continue
            mq, mc, d, b = mom(S, t1, T, rng); dC.append(d ** 2); dP.append((mq - np.prod(mu1[S])) ** 2); bnd.append(b ** 2); ks.append(len(S))
        pr[f"sigma{s:.2f}"] = {"MMD2_meanfield": float(np.mean(dC)), "se": float(np.std(dC) / np.sqrt(NOPS)), "MMD2_product": float(np.mean(dP)),
                               "MMD2_bound": float(np.mean(bnd)), "mean_k": float(np.mean(ks)), "max_k": int(np.max(ks))}
    pr["MMD2_meanfield_avg"] = float(np.mean([pr[f"sigma{s:.2f}"]["MMD2_meanfield"] for s in sig]))
    pr["MMD2_product_avg"] = float(np.mean([pr[f"sigma{s:.2f}"]["MMD2_product"] for s in sig]))
    pr["MMD2_bound_avg"] = float(np.mean([pr[f"sigma{s:.2f}"]["MMD2_bound"] for s in sig]))
    res[ds] = pr; print(ds, json.dumps(pr), flush=True)
    json.dump(res, open(ROOT + "/analysis/f10b_sigma_grid.json", "w"), indent=1)
