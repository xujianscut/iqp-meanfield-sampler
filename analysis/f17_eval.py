"""Evaluate the GPU-fitted mixture (f17_gpu.py logits) and the mean-field sampler with the estimator of f10/f10b,
on the same subset draws. Usage: python f17_eval.py <dataset>"""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys, json, time, numpy as np
A = ROOT + "/analysis/"
sys.path.insert(0, A)
from f17_mixture import evaluate, TEST_SIG, TRIPLE, load, CFG, split_params, NOPS
ds = sys.argv[1]; n, _ = CFG[ds]
lam = np.load(A + f"f17gpu_lam_{ds}.npy"); assert lam.shape == (n, 10000), lam.shape
res = json.load(open(A + f"f17gpu_{ds}.json")); assert not res["quick"] and res["n"] == n
t1, T = split_params(np.asarray(load(f"IqpSimulator_{ds}")), n)
t0 = time.perf_counter(); assert NOPS == 2000
res["mmd2_test_grid"] = evaluate(TEST_SIG, t1, T, lam, seed=0)
res["mmd2_circuit_bandwidths"] = evaluate(TRIPLE[ds], t1, T, lam, seed=1); res["eval_s"] = time.perf_counter() - t0
for key in ["mmd2_test_grid", "mmd2_circuit_bandwidths"]:
    for s, v in res[key].items(): print(key, s, f"meanfield {v['meanfield']:.3e}  mixture {v['mixture']:.3e}  mixture<mf {v['frac_mixture_better']:.2f}", flush=True)
json.dump(res, open(A + f"f17gpu_{ds}_eval.json", "w"), indent=1)
