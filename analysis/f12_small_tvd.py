"""F12: beyond MMD. Exact full distributions of trained 2-body IQP models (genomic windows, individual-level split)
vs the training-free mean-field sampler p_C(x) = E_z prod_i Bern(x_i; sin^2(th_i + sum_j th_ij z_j)).
Reports TVD, KL both ways, MMD^2 (training sigmas), and held-out NLL of IQP vs mean-field vs EM classical baseline."""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys, json, glob, itertools, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/analysis")
from f5lib import Exact, tvd, kl, H
from iqp_io import gates
from iqpopt.gen_qml.utils import sigma_heuristic
def split(th, n):
    T = np.zeros((n, n)); iu = np.triu_indices(n, 1); assert len(th) == n + len(iu[0]); T[iu] = th[n:]; return np.asarray(th[:n]), T + T.T
def p_meanfield(E, t1, T, chunk=1024):
    n = E.n; X = E.B.astype(float); Zs = 1 - 2 * E.B.astype(float); p = np.zeros(E.N)
    for c0 in range(0, E.N, chunk):
        Hf = t1[None] + Zs[c0:c0 + chunk] @ T; s = np.clip(np.sin(Hf) ** 2, 1e-300, 1 - 1e-16)
        L = X @ np.log(s).T + (1 - X) @ np.log1p(-s).T; p += np.exp(L).sum(1)
    p /= E.N; assert abs(p.sum() - 1) < 1e-8; return p
res = {}
files = sorted(glob.glob(ROOT + "/analysis/f5b/params_genomic_n*_w2_*_ind.npy"))
assert files, "no params yet"
for f in files:
    tag = f.split("params_genomic_")[1][:-4]; meta = json.load(open(f.replace("params_genomic_", "genomic_").replace(".npy", ".json")))
    n, off = meta["n"], meta["offset"]; th = np.load(f); gl = gates(n, 2); assert len(th) == len(gl)
    Xtr = pd.read_csv(ROOT + "/data/genomic/train_ind.csv", header=None).to_numpy(int)[:, off:off + n]
    Xte = pd.read_csv(ROOT + "/data/genomic/test_ind.csv", header=None).to_numpy(int)[:, off:off + n]
    E = Exact(n); sig = [float(x) for x in sigma_heuristic(Xtr, 3)]
    pQ = E.iqp_probs(th, [tuple(g[0]) for g in gl]) if isinstance(gl[0][0], (list, tuple)) else E.iqp_probs(th, gl)
    t1, T = split(th, n); pC = p_meanfield(E, t1, T)
    # sanity: a few moments of p_C vs closed form
    muC = E.wht(pC)
    for S in [(0,), (0, 1), (1, 3, 4), tuple(range(min(n, 6)))]:
        k = len(S); Z = 1 - 2 * ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1); out = np.ones(n, bool); out[list(S)] = False
        A = np.cos(2 * Z @ t1[list(S)]) * np.prod(np.cos(2 * Z @ T[np.ix_(S, out)]), axis=1); I = np.prod(np.cos(2 * Z @ T[np.ix_(S, S)]), axis=1)
        assert abs((A * I).mean() - muC[sum(1 << (n - 1 - i) for i in S)]) < 1e-9
    idx = E.idx(Xte); pe = E.empirical(Xte)
    nll = lambda q: float(-np.mean(np.log2(np.maximum(q[idx], 1e-300))))
    r = {"n": n, "TVD_QC": tvd(pQ, pC), "KL_Q||C": kl(pQ, pC), "KL_C||Q": kl(pC, pQ), "MMD2_QC": E.mmd2(pQ, pC, sig),
         "H_Q": H(pQ), "H_C": H(pC), "NLL_test_Q": nll(pQ), "NLL_test_C": nll(pC), "TVD_Q_test": tvd(pQ, pe), "TVD_C_test": tvd(pC, pe),
         "MMD2_Q_test": E.mmd2(pQ, pe, sig), "MMD2_C_test": E.mmd2(pC, pe, sig), "NLL_test_IQP_from_run": meta["IQP_trained"]["test_NLL_bits"],
         "NLL_test_maxent2_data": meta["maxent2_datamoments"]["test_NLL_bits"], "pair_rms_sqrt_n": float(np.sqrt(np.mean(T[np.triu_indices(n, 1)] ** 2) * n))}
    assert abs(r["NLL_test_Q"] - r["NLL_test_IQP_from_run"]) < 1e-6, (r["NLL_test_Q"], r["NLL_test_IQP_from_run"])
    res[tag] = r; print(tag, {k: round(v, 5) for k, v in r.items()}, flush=True)
json.dump(res, open(ROOT + "/analysis/f12_small_tvd.json", "w"), indent=1)
