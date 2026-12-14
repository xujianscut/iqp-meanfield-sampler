"""F14: exact ensemble-averaged MMD^2 between IQP and mean-field sampler for the Gaussian ensemble of Fig. 1.
theta_i ~ U[-pi, pi], theta_ij ~ N(0, v), v = c^2/n (i<j), kernel S ~ Bern(m/n)^n.
For |S| = k:  E_theta Delta^2 = 2^-k ((1 + e^{-8 k v})/2)^{n-k} E(1 - I)^2,
  E I   = D_{k,1},  E I^2 = 2^-k sum_l C(k,l) D_{l,2},
  D_{l,t} = 2^-l sum_b C(l,b) exp(-2 v t^2 [(k-2) l + (2b-l)^2]).
Limit: n^2 E MMD^2 -> 4 c^4 e^{x-m} (x^4 + 6x^3 + 6x^2),  x = (m/2) e^{-4c^2}.
Compares with the Monte Carlo estimates in f11_bound.json (argv[1], default f11_bound.json)."""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys, json, math, numpy as np
from mpmath import mp, mpf, binomial, exp
mp.dps = 40
KMAX = 45
def edelta2(k, n, c):
    v = mpf(c) ** 2 / n
    def D(l, t): return sum(binomial(l, b) * exp(-2 * v * t * t * ((k - 2) * l + (2 * b - l) ** 2)) for b in range(l + 1)) / mpf(2) ** l
    EI = D(k, 1); EI2 = sum(binomial(k, l) * D(l, 2) for l in range(k + 1)) / mpf(2) ** k
    return (1 - 2 * EI + EI2) * ((1 + exp(-8 * k * v)) / 2) ** (n - k) / mpf(2) ** k
def ens(n, c, m):
    a = mpf(m) / n
    return float(sum(binomial(n, k) * a ** k * (1 - a) ** (n - k) * edelta2(k, n, c) for k in range(2, KMAX + 1)))
def limit(c, m):
    x = m / 2 * math.exp(-4 * c * c); return 4 * c ** 4 * math.exp(x - m) * (x ** 4 + 6 * x ** 3 + 6 * x ** 2)
# self-checks: k=0,1 give zero; small-v expansion of the k-term matches 4c^4 k^2(k^2-1)(e^{-4c^2}/2)^k / n^2
assert abs(float(edelta2(1, 1000, 0.5))) < 1e-30
for k in [2, 3, 6]:
    n = 10 ** 7; c = 0.5
    r = float(edelta2(k, n, c)) * n * n / (4 * c ** 4 * k * k * (k * k - 1) * (math.exp(-4 * c * c) / 2) ** k)
    assert abs(r - 1) < 1e-4, (k, r)
src = sys.argv[1] if len(sys.argv) > 1 else ROOT + "/analysis/f11_bound.json"
syn = json.load(open(src))["synthetic"]; assert len(syn) == 72, len(syn)
out = []
for c in [0.5, 0.8]:
    for m in [4, 10]:
        L = limit(c, m)
        for n in [100, 200, 400, 800, 1600, 3200]:
            rr = [x["MMD2"] for x in syn if x["c"] == c and x["m"] == m and x["n"] == n]; assert len(rr) == 3
            E = ens(n, c, m)
            out.append({"c": c, "m": m, "n": n, "ensemble": E, "limit_over_n2": L / n ** 2, "mc_mean": float(np.mean(rr)),
                        "mc_se": float(np.std(rr, ddof=1) / np.sqrt(3)), "ratio_mc_over_ens": float(np.mean(rr) / E)})
            print(f"c={c} m={m} n={n}: n2*ens={E * n * n:.5g} limit={L:.5g} n2*mc={np.mean(rr) * n * n:.5g} ratio={np.mean(rr) / E:.3f}", flush=True)
json.dump(out, open(ROOT + "/analysis/f14_ensemble.json", "w"), indent=1)
