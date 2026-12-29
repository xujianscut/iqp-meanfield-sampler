"""F15: exact pair-moment lower bound on MMD^2(p_Q, p_C) for the public models.
For S = {i,j}, I_S = cos^2(2 th_ij), so mu_C = mu_Q cos^2(2 th_ij) and Delta = mu_Q sin^2(2 th_ij) exactly.
MMD^2_sigma >= a^2 (1-a)^{n-2} sum_{i<j} mu_Q({i,j})^2 sin^4(2 th_ij)  (all other subsets dropped; every term >= 0).
mu_Q({i,j}) exact from Lemma 1: (1/2)[A(+,+) + A(+,-)], A(z) = cos(2(th_i z_i + th_j z_j)) prod_{l != i,j} cos(2(th_il z_i + th_jl z_j))."""
import sys, json, itertools, numpy as np
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/analysis")
from iqp_io import load, CFG
SIG = {"genomic-805": [10.0187221, 7.70050841, 4.26859077], "dwave": [7.76208735, 6.1514226, 3.92810387],
       "MNIST": [9.88685997, 7.39053449, 3.38969025], "scale_free": [11.16914648, 8.3480109, 3.82475343]}
def split(th, n):
    T = np.zeros((n, n)); iu = np.triu_indices(n, 1); assert len(th) == n + len(iu[0]); T[iu] = th[n:]; return np.asarray(th[:n]), T + T.T
_iu = np.triu_indices(5, 1); assert list(zip(*_iu)) == list(itertools.combinations(range(5), 2))
def pair_moments(t1, T):
    n = len(t1); M = np.zeros((n, n))
    with np.errstate(all="ignore"):
        for i in range(n):
            out = []
            for s in (1., -1.):
                P = np.cos(2 * (T[i][None, :] + s * T)).prod(axis=1)          # prod over all l of cos(2(T_il + s T_jl)), row j
                P = P / np.cos(2 * T[i]) ** 2                                  # remove l = i and l = j (both equal cos(2 T_ij))
                out.append(np.cos(2 * (t1[i] + s * t1)) * P)
            M[i] = 0.5 * (out[0] + out[1])
    np.fill_diagonal(M, 0.); assert np.all(np.isfinite(M)); return M
def brute_check():  # verify pair_moments against the generic Lemma-1 evaluator on a small random instance
    rng = np.random.default_rng(3); n = 9; t1 = rng.uniform(-np.pi, np.pi, n); G = np.triu(rng.normal(0, .4, (n, n)), 1); T = G + G.T
    M = pair_moments(t1, T)
    for i, j in [(0, 1), (2, 7), (5, 8)]:
        S = [i, j]; out = np.ones(n, bool); out[S] = False; Z = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        mq = np.mean(np.cos(2 * Z @ t1[S]) * np.prod(np.cos(2 * Z @ T[np.ix_(S, out)]), axis=1))
        assert abs(mq - M[i, j]) < 1e-12, (mq, M[i, j])
if __name__ == "__main__":
    brute_check()
    f10 = json.load(open(ROOT + "/analysis/f10_mf_mmd.json")); res = {}
    for ds, sig in SIG.items():
        n, w = CFG[ds]; t1, T = split(np.asarray(load(f"IqpSimulator_{ds}")), n); M = pair_moments(t1, T); iu = np.triu_indices(n, 1)
        S2 = float(np.sum(M[iu] ** 2 * np.sin(2 * T[iu]) ** 4))
        lb = [((1 - np.exp(-1 / (2 * s * s))) / 2) ** 2 * (1 - (1 - np.exp(-1 / (2 * s * s))) / 2) ** (n - 2) * S2 for s in sig]
        meas = [f10[ds][f"sigma{s:.2f}"]["MMD2_meanfield"] for s in sig]
        res[ds] = {"lower_bound_avg": float(np.mean(lb)), "MMD2_avg": float(np.mean(meas)), "ratio_avg": float(np.mean(lb) / np.mean(meas)),
                   "per_sigma": [{"sigma": s, "lower": l, "MMD2": m} for s, l, m in zip(sig, lb, meas)],
                   "rms_pair_moment": float(np.sqrt(np.mean(M[iu] ** 2))), "n2_sum": float(n * n * S2)}
        print(ds, {k: (f"{v:.3g}" if isinstance(v, float) else "") for k, v in res[ds].items() if k != "per_sigma"},
              [f"{l:.2g}/{m:.2g}" for l, m in zip(lb, meas)], flush=True)
    json.dump(res, open(ROOT + "/analysis/f15_pair_lower.json", "w"), indent=1)
