"""F11: tighter bound and n-scaling for the mean-field sampler.
Delta(S) = mu_Q - mu_C = E_z[A(z)(1 - I(z))], A = cos(2 th_S.z) prod_{j notin S} cos(2 w_j.z), w_j = (th_ij)_{i in S},
I = prod_{j in S} cos(2 sum_{i in S\\j} th_ij z_i).
 B1 = 4 sum_{i<j in S} th_ij^2                                  (crude; uses |A| <= 1)
 B3 = B1 * exp(-2 k lam_min(M_S)),  M_S = sum_{j notin S} w_j w_j^T   (valid if 2 sum_{i in S}|th_ij| <= pi/2 for all j notin S;
      uses cos x <= exp(-x^2/2) on |x|<=pi/2 and z.z = k)
 B2 = sqrt(E A^2) sqrt(E (1-I)^2)                                (Cauchy-Schwarz, computed numerically)
(a) public models; MC (|S| > KEX) squares bias-corrected by var/N.
(b) synthetic dense couplings th_ij ~ N(0, c^2/n), th_i ~ U[-pi, pi], mean |S| fixed, n = 100..3200."""
import sys, json, itertools, numpy as np
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/analysis")
from iqp_io import load, CFG
KEX = 14; MC = 8192
def split(th, n):
    T = np.zeros((n, n)); iu = np.triu_indices(n, 1); assert len(th) == n + len(iu[0]); T[iu] = th[n:]; return np.asarray(th[:n]), T + T.T
def quant(S, t1, T, rng):
    k = len(S); out = np.ones(T.shape[0], bool); out[S] = False; exact = k <= KEX
    Z = (1 - 2 * ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1)) if exact else rng.choice([-1, 1], (MC, k))
    W = T[np.ix_(S, out)]                                   # (k, n-k): column j = w_j
    A = np.cos(2 * Z @ t1[S]) * np.prod(np.cos(2 * Z @ W), axis=1); I = np.prod(np.cos(2 * Z @ T[np.ix_(S, S)]), axis=1)
    D = A * (1 - I); d = float(np.mean(D)); muQ = float(A.mean())
    d2 = d * d - (0. if exact else float(D.var(ddof=1)) / len(D))   # unbiased estimate of Delta^2
    B1 = 4 * float(np.sum(np.triu(T[np.ix_(S, S)], 1) ** 2))
    cond = bool(2 * np.abs(W).sum(0).max() <= np.pi / 2) if k > 0 else True
    lam = float(np.linalg.eigvalsh(W @ W.T)[0]) if k > 0 else 0.
    B3 = B1 * np.exp(-2 * k * lam) if cond else np.nan
    B2 = float(np.sqrt(np.mean(A ** 2) * np.mean((1 - I) ** 2)))
    return d, muQ, B1, B2, B3, cond, exact, d2
def run(t1, T, a, nops, rng):
    n = len(t1); rows = []
    for _ in range(nops):
        S = np.flatnonzero(rng.random(n) < a)
        rows.append((0, 0, 0, 0, 0, True, True, 0, 0) if len(S) == 0 else quant(S, t1, T, rng) + (len(S),))
    R = np.array([r[:5] for r in rows], float); cond = np.array([r[5] for r in rows]); ex = np.array([r[6] for r in rows]); d2 = np.array([r[7] for r in rows]); ks = np.array([r[8] for r in rows])
    B3 = np.where(cond, R[:, 4], R[:, 2])                    # fall back to B1 where the B3 condition fails
    return {"MMD2": float(np.mean(d2)), "MMD2_naive": float(np.mean(R[:, 0] ** 2)), "MMD2_B1": float(np.mean(R[:, 2] ** 2)), "MMD2_B2": float(np.mean(R[:, 3] ** 2)),
            "MMD2_B3": float(np.mean(B3 ** 2)), "frac_cond": float(cond.mean()), "frac_exact": float(ex.mean()), "frac_mc_kge2": float(np.mean(~ex[ks >= 2])) if np.any(ks >= 2) else 0., "mean_k": float(ks.mean()),
            "violations_B1": int(np.sum(np.abs(R[:, 0]) > R[:, 2] + 1e-12)), "violations_B3": int(np.sum(cond & ex & (np.abs(R[:, 0]) > R[:, 4] + 1e-12))), "MMD2_B3_over_MMD2": float(np.mean(B3 ** 2) / max(np.mean(d2), 1e-300)),
            "median_ratio_B3_over_abs": float(np.median((B3 / np.maximum(np.abs(R[:, 0]), 1e-300))[ks >= 2]))}
res = {"public": {}, "synthetic": []}
SIG = {"genomic-805": [10.0187221, 7.70050841, 4.26859077], "dwave": [7.76208735, 6.1514226, 3.92810387],
       "MNIST": [9.88685997, 7.39053449, 3.38969025], "scale_free": [11.16914648, 8.3480109, 3.82475343]}
for ds, sig in SIG.items():
    n, w = CFG[ds]; t1, T = split(np.asarray(load(f"IqpSimulator_{ds}")), n); rng = np.random.default_rng(1)
    rs = [run(t1, T, (1 - np.exp(-1 / (2 * s ** 2))) / 2, 1000, rng) for s in sig]
    res["public"][ds] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
    print(ds, {k: f"{v:.3g}" for k, v in res["public"][ds].items()}, flush=True)
json.dump(res, open(ROOT + "/analysis/f11_bound.json", "w"), indent=1)
for c in [0.5, 0.8]:
    for m in [4, 10]:
        for n in [100, 200, 400, 800, 1600, 3200]:
            for seed in range(3):
                rng = np.random.default_rng(seed); G = rng.normal(0, c / np.sqrt(n), (n, n)); T = np.triu(G, 1); T = T + T.T
                t1 = rng.uniform(-np.pi, np.pi, n)
                r = run(t1, T, m / n, 800, rng); r.update({"c": c, "m": m, "n": n, "seed": seed}); res["synthetic"].append(r)
            rr = [x for x in res["synthetic"] if x["c"] == c and x["m"] == m and x["n"] == n]
            print(f"c={c} m={m} n={n}: MMD2={np.mean([x['MMD2'] for x in rr]):.3g} B3={np.mean([x['MMD2_B3'] for x in rr]):.3g} "
                  f"B1={np.mean([x['MMD2_B1'] for x in rr]):.3g} cond={np.mean([x['frac_cond'] for x in rr]):.2f}", flush=True)
            json.dump(res, open(ROOT + "/analysis/f11_bound.json", "w"), indent=1)
