"""F28: MMD^2 rows of the small-n table in the training kernel (mean of MMD^2_sigma over the three training bandwidths), and the pairwise
maximum-entropy model fitted by damped Newton to an infinity-norm gradient below 1e-9.
Q: circuit, C: sampler (n <= 16), M: maximum entropy, each against the test windows; QC: circuit against sampler.
Usage: f28_training_kernel.py 8|12|16|20   (writes f28_n<n>.json), then f28_training_kernel.py merge. n = 20 needs about 4 GB of memory."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, HERE); ROOT = os.environ.get("IQP_ROOT", os.path.dirname(HERE[:-1]))
if sys.argv[1] == "merge":
    res = {}
    for n in (8, 12, 16, 20): res |= json.load(open(HERE + f"f28_n{n}.json"))
    assert len(res) == 20; json.dump(res, open(HERE + "f28_training_kernel.json", "w"), indent=1)
    for n in (8, 12, 16, 20):
        R = [r for r in res.values() if r["n"] == n]; os.remove(HERE + f"f28_n{n}.json")
        print(n, {k: f"{1e4 * np.mean([r[k] for r in R]):.2f}" for k in ("QC", "Q", "C", "M") if k in R[0]}, "max. entropy better in MMD, log loss, TV:", sum(r["M"] < r["Q"] for r in R), sum(r["M_nll"] < r["Q_nll"] for r in R), sum(r["M_tv"] < r["Q_tv"] for r in R))
    sys.exit()
import pandas as pd
from f5lib import Exact
from f16_kl import split, p_meanfield_full
from iqp_io import gates
n = int(sys.argv[1]); X = lambda s: pd.read_csv(f"{ROOT}/data/genomic/{s}_ind.csv", header=None).to_numpy(int); Xtr, Xte = X("train"), X("test")
E = Exact(n); Zs = 1. - 2 * E.B; iu = np.triu_indices(n, 1); F = np.concatenate([Zs, Zs[:, iu[0]] * Zs[:, iu[1]]], 1)
def maxent(p):
    mu = p @ F; lam = np.zeros(F.shape[1])
    def f(l): u = F @ l; b = u.max(); return np.log(np.exp(u - b).sum()) + b - l @ mu, u
    v, u = f(lam)
    for _ in range(60):
        q = np.exp(u - u.max()); q /= q.sum(); m = q @ F; g = m - mu
        if np.abs(g).max() < 1e-9: return q, float(np.abs(g).max())
        Hs = np.zeros((len(mu),) * 2)
        for i in range(0, E.N, 1 << 16): Fi = F[i:i + (1 << 16)]; Hs += (Fi * q[i:i + (1 << 16), None]).T @ Fi
        st = np.linalg.solve(Hs - np.outer(m, m) + 1e-12 * np.eye(len(mu)), -g); t = 1.
        while True:
            v2, u2 = f(lam + t * st)
            if v2 <= v + 1e-4 * t * (g @ st) + 1e-13: break
            t /= 2; assert t > 1e-8
        lam, v, u = lam + t * st, v2, u2
    raise RuntimeError("Newton did not converge")
old = json.load(open(HERE + "f16_kl_trained.json")); res = {}
for tag, v in old.items():
    if v["n"] != n: continue
    m = json.load(open(HERE + f"f5b/genomic_{tag}.json")); o, sig = m["offset"], m["sig"]; assert len(sig) == 3
    pe, pt = E.empirical(Xte[:, o:o + n]), E.empirical(Xtr[:, o:o + n]); th = np.load(HERE + f"f5b/params_genomic_{tag}.npy"); pQ = E.iqp_probs(th, gates(n, 2)); pM, gm = maxent(pt)
    r = {"n": n, "Q": E.mmd2(pQ, pe, sig), "M": E.mmd2(pM, pe, sig), "grad": gm, "M_nll": float(-np.log2(np.maximum(pM[E.idx(Xte[:, o:o + n])], 1e-300)).mean()), "M_tv": float(.5 * np.abs(pM - pe).sum()),
         "Q_nll": v["vs_data"]["IQP"]["NLL_test"], "Q_tv": v["vs_data"]["IQP"]["TVD_test"]}
    assert abs(r["Q"] / m["IQP_trained"]["MMD_to_test"] - 1) < 1e-6
    if n <= 16: pC = p_meanfield_full(E, *split(th, n)); r |= {"C": E.mmd2(pC, pe, sig), "QC": E.mmd2(pQ, pC, sig)}
    res[tag] = r; print(tag, r, flush=True)
assert len(res) == 5; json.dump(res, open(HERE + f"f28_n{n}.json", "w"), indent=1)
