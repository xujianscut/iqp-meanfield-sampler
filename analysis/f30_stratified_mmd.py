"""F30: second estimate of MMD^2 between circuit and sampler for the public models: pairs summed exactly (f15), only |S| >= 3 sampled.
Usage: f30_stratified_mmd.py dwave|MNIST|genomic-805|scale_free   (updates f30_stratified_mmd.json; run one model at a time)"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, HERE); ROOT = os.environ.get("IQP_ROOT", os.path.dirname(HERE[:-1]))
from scipy.stats import binom
from iqp_io import load, CFG
from f10_mf_mmd import SIG, split, mom
ds = sys.argv[1]; N = 2000; n = CFG[ds][0]; t1, T = split(load(f"IqpSimulator_{ds}"), n); f15 = json.load(open(HERE + "f15_pair_lower.json"))[ds]; per = []
for s in SIG[ds]:
    rng = np.random.default_rng([7, int(100 * s)]); a = (1 - np.exp(-1 / (2 * s * s))) / 2; pair = [r["lower"] for r in f15["per_sigma"] if abs(r["sigma"] - s) < 1e-6][0]; p = binom.sf(2, n, a); d = []
    while len(d) < N:
        S = np.flatnonzero(rng.random(n) < a)
        if len(S) >= 3: d.append(mom(S, t1, T, rng)[2])
    d = np.array(d); per.append({"sigma": s, "pair": pair, "p3": float(p), "est": float(pair + p * d.mean()), "se": float(p * d.std(ddof=1) / N ** .5)}); print(ds, per[-1], flush=True)
r = {"per": per, "avg": float(np.mean([o["est"] for o in per])), "se": float(np.sqrt(sum(o["se"] ** 2 for o in per)) / 3)}; print(ds, r["avg"], "+-", r["se"])
f = HERE + "f30_stratified_mmd.json"; out = json.load(open(f)) if os.path.exists(f) else {}; out[ds] = r; json.dump(out, open(f, "w"), indent=1)
