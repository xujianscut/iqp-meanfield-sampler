"""F13: per-order agreement, four public models. Random k-subsets (and contiguous for genomic), exact mu_Q and mu_C.
relvec = ||mu_C - mu_Q|| / ||mu_Q||; for genomic/dwave also bias-corrected relative error of each model vs held-out data."""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/analysis")
from iqp_io import load, CFG
KS = [1, 2, 3, 4, 6, 8, 10]; NP = 300
def split(th, n):
    T = np.zeros((n, n)); iu = np.triu_indices(n, 1); assert len(th) == n + len(iu[0]); T[iu] = th[n:]; return np.asarray(th[:n]), T + T.T
def mom(S, t1, T):
    k = len(S); Z = 1 - 2 * ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1); out = np.ones(T.shape[0], bool); out[S] = False
    A = np.cos(2 * Z @ t1[S]) * np.prod(np.cos(2 * Z @ T[np.ix_(S, out)]), axis=1); I = np.prod(np.cos(2 * Z @ T[np.ix_(S, S)]), axis=1)
    return A.mean(), (A * I).mean()
TEST = {"genomic-805": ROOT + "/data/genomic/test.csv", "dwave": ROOT + "/data/dwave/test.csv"}
res = {}
for ds in ["genomic-805", "dwave", "MNIST", "scale_free"]:
    n, w = CFG[ds]; t1, T = split(np.asarray(load(f"IqpSimulator_{ds}")), n); rng = np.random.default_rng(7)
    Xte = pd.read_csv(TEST[ds], header=None).to_numpy(int) if ds in TEST else None
    if Xte is not None: assert Xte.shape[1] == n and set(np.unique(Xte)) <= {0, 1}
    res[ds] = {}
    for fam in (["random", "contig"] if ds == "genomic-805" else ["random"]):
        for k in KS:
            ops = [np.sort(rng.choice(n, k, replace=False)) if fam == "random" else np.arange(s, s + k) for s in rng.integers(0, n - k, NP)]
            M = np.array([mom(S, t1, T) for S in ops]); mq, mc = M.T
            r = {"relvec_C_vs_Q": float(np.linalg.norm(mc - mq) / np.linalg.norm(mq)), "rms_Q": float(np.sqrt(np.mean(mq ** 2)))}
            if Xte is not None:
                O = np.zeros((NP, n), int)
                for i, S in enumerate(ops): O[i, S] = 1
                mt = (1 - 2 * ((Xte @ O.T) % 2)).mean(0); vt = (1 - mt ** 2) / len(Xte); t2 = np.mean(mt ** 2 - vt)
                r.update({"test_rms_bc": float(np.sqrt(max(t2, 0))), "relerr_Q_test": float(np.mean((mq - mt) ** 2 - vt) / t2) if t2 > 1e-5 else None,
                          "relerr_C_test": float(np.mean((mc - mt) ** 2 - vt) / t2) if t2 > 1e-5 else None})
            res[ds][f"{fam}_k{k}"] = r; print(ds, fam, k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()}, flush=True)
    json.dump(res, open(ROOT + "/analysis/f13_orders.json", "w"), indent=1)
