"""F31: the sqrt(n) threshold (Theorem 5) and the disjoint pairs (Proposition 2). A group of s = floor(sqrt n) qubits with all pairs coupled by 1/sqrt(n):
exact probability of odd parity under the sampler, (1 - mu_C) / 2, which bounds the total variation distance from below; limit (1 - 1/sqrt 5) / 2."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, HERE); ROOT = os.environ.get("IQP_ROOT", os.path.dirname(HERE[:-1]))
from scipy.stats import binom
def mu_group(s, t): p = np.arange(s + 1); L = 2. * p - s; return float((binom.pmf(p, s, .5) * np.cos(2 * t * (L - 1)) ** p * np.cos(2 * t * (L + 1)) ** (s - p)).sum())
def brute(s, t): Z = 1 - 2 * ((np.arange(2 ** s)[:, None] >> np.arange(s)) & 1); return float(np.cos(2 * t * (Z.sum(1, keepdims=True) - Z)).prod(1).mean())
assert abs(mu_group(9, .17) - brute(9, .17)) < 1e-12; out = {"limit": .5 * (1 - 5 ** -.5), "odd_parity": {}, "many_groups": {}}
for e in range(2, 8):
    n = 10 ** e; s = int(n ** .5); m = mu_group(s, n ** -.5); out["odd_parity"][n] = (1 - m) / 2; out["many_groups"][n] = 1 - ((1 + m) / 2) ** (n // (2 * s))
for n in (4, 8):        # disjoint pairs: enumeration against 1 - ((1 + cos^2(2c/sqrt n)) / 2)^(n/2)
    for c in (.4, 1.):
        t = c / n ** .5; p = np.sin(t) ** 2; pq2, pc2 = np.array([1 - p, 0, 0, p]), np.outer([1 - p, p], [1 - p, p]).ravel(); q, k = np.ones(1), np.ones(1)
        for _ in range(n // 2): q, k = np.kron(q, pq2), np.kron(k, pc2)
        assert abs(.5 * np.abs(q - k).sum() - (1 - ((1 + np.cos(2 * t) ** 2) / 2) ** (n / 2))) < 1e-12
print(json.dumps(out, indent=1)); json.dump(out, open(HERE + "f31_threshold.json", "w"), indent=1)
