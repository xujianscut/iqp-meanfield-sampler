"""F18: total variation between circuit and sampler on local marginals (Theorem on local marginals).
For each public model, 64 random k-qubit sets A (k = 4, 6): exact marginals from all 2^k parity moments
(Lemma 1 and Eq. 4) by inverse Walsh transform, TV, F_A and the bound c0 F_A, c0 = (1+sqrt15)/2 + 1 + sqrt3.
A brute-force state-vector check at n = 7 fixes the conventions."""
import sys, json, numpy as np
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/analysis")
from iqp_io import load, CFG
from meanfield import split_params
C0 = (1 + np.sqrt(15)) / 2 + 1 + np.sqrt(3)
OUT = ROOT + "/analysis/f18_local_tv.json"


def marginals(t1, T, A):
    k = len(A); n = len(t1); muQ = np.ones(2 ** k); muC = np.ones(2 ** k)
    for mask in range(1, 2 ** k):
        S = [A[i] for i in range(k) if mask >> i & 1]; out = np.ones(n, bool); out[S] = False; s = len(S)
        Z = 1 - 2 * ((np.arange(2 ** s)[:, None] >> np.arange(s)) & 1)
        with np.errstate(all="ignore"):
            q = np.cos(2 * Z @ t1[S]) * np.prod(np.cos(2 * Z @ T[np.ix_(S, out)]), axis=1)
            inner = np.prod(np.cos(2 * Z @ T[np.ix_(S, S)]), axis=1)
        assert np.all(np.isfinite(q)) and np.all(np.isfinite(inner))
        muQ[mask], muC[mask] = q.mean(), (q * inner).mean()
    idx = np.arange(2 ** k); H = (-1.) ** np.array([[bin(a & b).count("1") for b in idx] for a in idx])
    return H @ muQ / 2 ** k, H @ muC / 2 ** k


def statevector_marginal(t1, T, A):
    n = len(t1); z = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
    psi = (np.exp(-1j * (z @ t1 + 0.5 * np.einsum("bi,ij,bj->b", z, T, z))) / np.sqrt(2 ** n)).reshape([2] * n)
    for ax in range(n):
        psi = np.moveaxis(psi, ax, 0); psi = np.stack([psi[0] + psi[1], psi[0] - psi[1]]) / np.sqrt(2); psi = np.moveaxis(psi, 0, ax)
    p = np.abs(psi.reshape(-1)) ** 2; marg = np.zeros(2 ** len(A))
    for i in range(2 ** n): marg[sum(((i >> a) & 1) << j for j, a in enumerate(A))] += p[i]
    return marg


rng = np.random.default_rng(0); err = 0.
for _ in range(5):
    n = 7; t1 = rng.uniform(-np.pi, np.pi, n); G = np.triu(rng.normal(0, 0.7, (n, n)), 1); T = G + G.T; A = [0, 2, 3, 6]
    err = max(err, np.abs(marginals(t1, T, A)[0] - statevector_marginal(t1, T, A)).max())
assert err < 1e-12, err
res = {"c0": C0, "statevector_check_maxerr": err}
for ds in ["genomic-805", "MNIST", "dwave", "scale_free"]:
    n, w = CFG[ds]; th = np.asarray(load(f"IqpSimulator_{ds}")); assert len(th) == n + n * (n - 1) // 2, ds
    t1, T = split_params(th, n); r = {}
    for k in [4, 6]:
        tv, F = [], []
        for _ in range(64):
            A = list(np.sort(rng.choice(n, k, replace=False))); PQ, PC = marginals(t1, T, A)
            assert abs(PQ.sum() - 1) < 1e-9 and PQ.min() > -1e-9 and PC.min() > -1e-9
            tv.append(0.5 * np.abs(PQ - PC).sum()); F.append(sum(T[A[i], A[j]] ** 2 for i in range(k) for j in range(i + 1, k)))
        tv, F = np.array(tv), np.array(F)
        assert np.all(tv <= np.minimum(1, C0 * F) + 1e-12), (ds, k)
        r[f"k{k}"] = {"TV_mean": float(tv.mean()), "TV_max": float(tv.max()), "bound_mean": float(np.minimum(1, C0 * F).mean()),
                      "ratio_TV_over_F_max": float((tv / np.maximum(F, 1e-300)).max())}
    res[ds] = r; print(ds, json.dumps(r), flush=True)
json.dump(res, open(OUT, "w"), indent=1)
