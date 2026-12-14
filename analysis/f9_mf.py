"""F9: independent check of the reviewer's claims.
(1) exact k-moment of a 1+2-body IQP: mu_Q(S) = E_{z_S}[cos(2 th_S.z) prod_{j notin S} cos(2 sum_{i in S} th_ij z_i)]
(2) training-free classical sampler: z ~ U{+-1}^n, h_i = th_i + sum_j th_ij z_j, x_i ~ Bern(sin^2 h_i) independently
    its moment: mu_C(S) = mu_Q-integrand times prod_{j in S} cos(2 sum_{i in S, i!=j} th_ij z_i)
(3) bound |mu_Q - mu_C| <= 4 sum_{i<j in S} th_ij^2."""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys, json, itertools, glob, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/analysis")
from f5lib import Exact
from iqp_io import load, CFG, gates

def split(th, n):
    T = np.zeros((n, n)); k = n
    for i, j in itertools.combinations(range(n), 2): T[i, j] = T[j, i] = th[k]; k += 1
    assert k == len(th); return np.asarray(th[:n]), T
def moments(S, t1, T):
    S = list(S); k = len(S); Z = 1 - 2 * ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1)       # (2^k, k)
    a = np.cos(2 * Z @ t1[S]); F = np.cos(2 * Z @ T[S, :])                                           # (2^k, n)
    out = np.ones(n_ := T.shape[0], bool); out[S] = False
    q = a * np.prod(F[:, out], axis=1)
    inner = np.prod(np.cos(2 * Z @ T[np.ix_(S, S)]), axis=1)                                         # T[S,S] has zero diagonal
    return float(q.mean()), float((q * inner).mean()), float(4 * np.sum(np.triu(T[np.ix_(S, S)], 1) ** 2))

# ---- (A) brute-force check at n=10 ----
n = 10; E = Exact(n); rng = np.random.default_rng(0); gl = gates(n, 2)
th = np.concatenate([rng.normal(0, .6, n), rng.normal(0, .35, len(gl) - n)]); t1, T = split(th, n)
muQ_bf = E.wht(E.iqp_probs(th, gl))
Zall = 1 - 2 * E.B.astype(float)                                   # all z configs (as +-1)
H = t1[None] + Zall @ T                                            # (2^n, n) effective fields
P1 = np.sin(H) ** 2                                                # P(x_i=1|z)
pC = np.zeros(E.N)
for zi in range(E.N): pC += np.prod(np.where(E.B == 1, P1[zi][None], 1 - P1[zi][None]), axis=1)
pC /= E.N; muC_bf = E.wht(pC)
eq, ec, viol = 0, 0, 0
for k in range(1, 6):
    for S in itertools.combinations(range(n), k):
        idx = sum(1 << (n - 1 - i) for i in S); q, c, b = moments(S, t1, T)
        eq = max(eq, abs(q - muQ_bf[idx])); ec = max(ec, abs(c - muC_bf[idx])); viol += abs(muQ_bf[idx] - muC_bf[idx]) > b + 1e-12
print(f"n=10 brute force: max|muQ formula - exact| = {eq:.2e}, max|muC formula - exact sampler| = {ec:.2e}, bound violations = {viol}", flush=True)
assert eq < 1e-10 and ec < 1e-10 and viol == 0

