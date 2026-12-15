"""F19: does the IQP circuit's high-order structure help when the training objective can see high orders?
Same genomic windows as Fig. 3 (individual split). Objective: exact Gaussian-kernel MMD^2 to the training data,
bandwidths = iqpopt median heuristic x SS; smaller SS -> kernel weight a -> 1/2 -> all orders weighted.
Models trained on the SAME exact objective, same parameter count n + n(n-1)/2:
  IQP  : two-body IQP circuit (Born probabilities, exact)
  Ising: classical pairwise exponential family p ~ exp(sum h_i z_i + sum J_ij z_i z_j)
Also: mean-field sampler built from the trained IQP, and maxent2 (Ising fitted by maximum likelihood, objective-free baseline).
Reports test NLL (bits), test TVD, train objective, test MMD at the training bandwidths.
Usage: f19_orders_objective.py n seed"""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys, json, time, numpy as np, pandas as pd, jax, jax.numpy as jnp, optax
sys.path.insert(0, ROOT + "/analysis")
from f5lib import Exact, fit_maxent2
from iqp_io import gates
from f16_kl import logpC_points, split
from iqpopt.gen_qml.utils import sigma_heuristic
jax.config.update("jax_enable_x64", True)
LN2 = np.log(2); A = ROOT + "/analysis/"
import os; SS_LIST = [1.0, 0.5, 0.3, 0.15]; STEPS = int(os.environ.get("STEPS", 6000)); LR = 0.02; RESTARTS = 2

n = int(sys.argv[1]); seed = int(sys.argv[2]); rng = np.random.default_rng(100 + seed)
Xtr_all = pd.read_csv(ROOT + "/data/genomic/train_ind.csv", header=None).to_numpy(int)
Xte_all = pd.read_csv(ROOT + "/data/genomic/test_ind.csv", header=None).to_numpy(int)
assert Xtr_all.shape[1] == 805 and Xte_all.shape[1] == 805
off = int(rng.integers(0, 805 - n)); Xtr, Xte = Xtr_all[:, off:off + n], Xte_all[:, off:off + n]
E = Exact(n); N = E.N; p_tr = E.empirical(Xtr); p_te = E.empirical(Xte); it = E.idx(Xte)
Zs = 1. - 2 * E.B.astype(float); iu = np.triu_indices(n, 1)
F = jnp.array(np.concatenate([Zs, Zs[:, iu[0]] * Zs[:, iu[1]]], 1))   # (N, n + n(n-1)/2): features z_i, z_i z_j
P = F.shape[1]; assert P == n + n * (n - 1) // 2

def wht(v):
    h = 1
    while h < N:
        v = v.reshape(-1, 2, h); v = jnp.stack([v[:, 0] + v[:, 1], v[:, 0] - v[:, 1]], 1).reshape(-1); h *= 2
    return v
def p_iqp(th):
    amp = wht(jnp.exp(-1j * (F @ th))) / N; return jnp.abs(amp) ** 2
def p_ising(lam):
    l = F @ lam; return jnp.exp(l - jax.scipy.special.logsumexp(l))

# check the IQP map against the reference implementation (gate order = singles then triu pairs)
th_chk = np.random.default_rng(0).normal(0, 0.5, P); gl = gates(n, 2); assert len(gl) == P
assert np.abs(np.asarray(p_iqp(jnp.array(th_chk))) - E.iqp_probs(th_chk, gl)).max() < 1e-12

mu_tr = jnp.array(E.wht(p_tr)); mu_te = E.wht(p_te)
sig0 = [float(s) for s in sigma_heuristic(Xtr, 3)]
m1 = (Xtr.mean(0)); zbar = np.clip(1 - 2 * m1, -0.999, 0.999)

def train(model, ws, init, key):
    def loss(par):
        d = wht(model(par)) - mu_tr; return sum((w * d ** 2).sum() for w in ws) / len(ws)
    sched = optax.cosine_decay_schedule(LR, STEPS); opt = optax.adam(sched); st = opt.init(init); par = init
    g = jax.jit(jax.value_and_grad(loss)); hist = []
    for t in range(STEPS):
        l, gr = g(par); up, st = opt.update(gr, st); par = optax.apply_updates(par, up)
        if t in (STEPS // 2, STEPS - 1): hist.append(float(l))
    return par, float(loss(par)), hist

def init_iqp(r): return jnp.array(np.concatenate([np.arccos(zbar) / 2, r.normal(0, 0.01, P - n)]))
def init_ising(r): return jnp.array(np.concatenate([np.arctanh(zbar), r.normal(0, 0.01, P - n)]))

def metrics(q, ws_np):
    q = np.asarray(q); d = E.wht(q) - mu_te
    return {"NLL_test": float(-np.mean(np.log(np.maximum(q[it], 1e-300))) / LN2), "TVD_test": 0.5 * float(np.abs(q - p_te).sum()),
            "MMD2_test": float(np.mean([(w * d ** 2).sum() for w in ws_np]))}

t0 = time.time()
q_me = fit_maxent2(E, p_tr)
res = {"n": n, "seed": seed, "offset": off, "sig0": sig0, "NLL_train_emp_entropy": None, "runs": {}}
for SS in SS_LIST:
    sig = [s * SS for s in sig0]; ws_np = [E.w(s) for s in sig]; ws = [jnp.array(w) for w in ws_np]
    a = [(1 - np.exp(-1 / (2 * s * s))) / 2 for s in sig]
    out = {"sig": sig, "m": [ai * n for ai in a]}
    for name, model, init in [("IQP", p_iqp, init_iqp), ("Ising_sameobj", p_ising, init_ising)]:
        best = None
        for r in range(RESTARTS):
            par, L, hist = train(model, ws, init(np.random.default_rng(1000 * seed + r)), r)
            if best is None or L < best[1]: best = (par, L, hist)
        par, L, hist = best; q = model(par)
        out[name] = {"train_obj": L, "obj_half_vs_end": hist, **metrics(q, ws_np)}
        if name == "IQP":
            t1, T = split(np.asarray(par), n); lp = logpC_points(E.B, t1, T); pC = np.exp(lp); assert abs(pC.sum() - 1) < 1e-8
            dC = E.wht(pC) - np.asarray(mu_tr)
            out["IQP_meanfield"] = {"train_obj": float(np.mean([(w * dC ** 2).sum() for w in ws_np])), **metrics(pC, ws_np)}
            out["IQP_pair_rms"] = float(np.sqrt(np.mean(np.asarray(par)[n:] ** 2)))
    out["maxent2_ML"] = metrics(q_me, ws_np)
    res["runs"][str(SS)] = out
    print(f"n{n} s{seed} SS{SS} m={np.round(out['m'], 2).tolist()} NLL:",
          {k: round(out[k]["NLL_test"], 3) for k in ["IQP", "IQP_meanfield", "Ising_sameobj", "maxent2_ML"]},
          "obj:", {k: f"{out[k]['train_obj']:.2e}" for k in ["IQP", "IQP_meanfield", "Ising_sameobj"]}, f"{time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(A + f"f19/f19_n{n}_s{seed}.json", "w"), indent=1)
