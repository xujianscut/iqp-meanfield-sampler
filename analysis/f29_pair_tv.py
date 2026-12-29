"""F29: total variation distance |mu_Q| sin^2(2 theta_ij) / 2 on all pairs of qubits of the public models, row norms, and the bound of Corollary 1."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, HERE); ROOT = os.environ.get("IQP_ROOT", os.path.dirname(HERE[:-1]))
from iqp_io import load, CFG
from f15_pair_lower import pair_moments, split, brute_check, SIG
brute_check(); out = {}
for ds in SIG:
    n = CFG[ds][0]; t1, T = split(load(f"IqpSimulator_{ds}"), n); M = pair_moments(t1, T); iu = np.triu_indices(n, 1); tv = np.abs(M[iu]) * np.sin(2 * T[iu]) ** 2 / 2; p = int(tv.argmax()); i, j = iu[0][p], iu[1][p]
    F = (T[iu] ** 2).sum(); r2 = (T ** 2).sum(1); U = (T[iu] ** 4).sum(); a = (1 - np.exp(-.5 / np.array(SIG[ds]) ** 2)) / 2
    out[ds] = {"max": float(tv.max()), "pair_one_based": [int(i + 1), int(j + 1)], "theta": float(T[i, j]), "mu_Q": float(M[i, j]), "mu_C": float(M[i, j] * np.cos(2 * T[i, j]) ** 2), "mean": float(tv.mean()), "fraction_above_0.01": float((tv > .01).mean()),
               "max_row_norm": float(r2.max() ** .5), "sqrt_n_max_theta": float(n ** .5 * np.abs(T).max()), "corollary1_bound": float(np.mean(16 * (a ** 4 * F ** 2 + a ** 3 * (r2 ** 2).sum() + a ** 2 * U)))}
    print(ds, out[ds], flush=True)
json.dump(out, open(HERE + "f29_pair_tv.json", "w"), indent=1)
