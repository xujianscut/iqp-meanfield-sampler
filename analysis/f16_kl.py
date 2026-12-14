"""F16: KL divergences beyond the kernel, as a function of n.
(1) circuit vs training-free sampler: KL(p_Q||p_C), KL(p_C||p_Q), TVD
    exact enumeration for n <= 16; for n > 16 Monte Carlo over x with log p_C(x) exact (enumerating all z), checked against exact at n = 16.
(2) classical models learned from N_SHOT samples of the circuit (as hardware shots): KL(p_Q||model) for
    maxent2 (pairwise max-ent matched to the shots' 1-, 2-point moments) and NADE (autoregressive net, max likelihood).
(3) distance to data: held-out NLL (= KL(data||model) + const) of circuit, sampler, maxent2 and NADE fitted to the training data.
All KL in bits. Usage: f16_kl.py trained | synthetic"""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys, json, glob, time, numpy as np, pandas as pd, jax, jax.numpy as jnp, optax
sys.path.insert(0, ROOT + "/analysis")
from f5lib import Exact, fit_maxent2
from iqp_io import gates
from meanfield import sample_meanfield
from scipy.special import logsumexp
LN2 = np.log(2); N_SHOT = 100_000; N_MC = 4000; NEXACT = 16
A = ROOT + "/analysis/"

def split(th, n):
    T = np.zeros((n, n)); iu = np.triu_indices(n, 1); assert len(th) == n + len(iu[0]); T[iu] = th[n:]; return np.asarray(th[:n]), T + T.T

def logpC_points(X, t1, T, zchunk=1 << 13):
    """exact log p_C(x) (nats) for rows of X, enumerating all z in {+-1}^n."""
    n = len(t1); X = np.asarray(X, float); out = np.full(len(X), -np.inf)
    for z0 in range(0, 2 ** n, zchunk):
        ii = np.arange(z0, min(z0 + zchunk, 2 ** n)); Z = 1. - 2 * ((ii[:, None] >> np.arange(n)) & 1)
        with np.errstate(all="ignore"):
            s = np.clip(np.sin(t1 + Z @ T) ** 2, 1e-300, 1 - 1e-16); L = np.log(s) @ X.T + np.log1p(-s) @ (1 - X).T
        out = np.logaddexp(out, logsumexp(L, axis=0))
    return out - n * LN2

def p_meanfield_full(E, t1, T):
    lp = np.concatenate([logpC_points(E.B[i:i + 4096], t1, T) for i in range(0, E.N, 4096)]); p = np.exp(lp)
    assert abs(p.sum() - 1) < 1e-8, p.sum(); return p

def kl_bits(p, q): m = p > 0; return float((p[m] * (np.log(p[m]) - np.log(np.maximum(q[m], 1e-300)))).sum() / LN2)
def hell2(p, q): return float(1 - np.sum(np.sqrt(p * q)))
def mmd2_a(E, p, q, a):
    """MMD^2 with subset weights a^|S| (1-a)^{n-|S|}; a = 1/2 gives sum_x (p-q)^2 (all orders equally)."""
    d = E.wht(p) - E.wht(q); return float(((a ** E.popc * (1 - a) ** (E.n - E.popc)) * d ** 2).sum())
A_GRID = [0.1, 0.25, 0.5]
def a_of_sigma(s): return (1 - np.exp(-1 / (2 * s * s))) / 2
def dist_metrics(E, p, q, a_tr):
    r = {"KL_pq": kl_bits(p, q), "KL_qp": kl_bits(q, p), "TVD": 0.5 * float(np.abs(p - q).sum()), "H2": hell2(p, q), "MMD2_atrain": mmd2_a(E, p, q, a_tr)}
    for a in A_GRID: r[f"MMD2_a{a}"] = mmd2_a(E, p, q, a)
    return r

def circuit_vs_sampler(E, pQ, t1, T, rng, exact):
    if exact:
        pC = p_meanfield_full(E, t1, T)
        return {"KL_QC": kl_bits(pQ, pC), "KL_CQ": kl_bits(pC, pQ), "TVD": 0.5 * float(np.abs(pQ - pC).sum()), "H2": hell2(pQ, pC), "method": "exact"}, pC
    xi = rng.choice(E.N, size=N_MC, p=pQ); lq = np.log(pQ[xi]); lc = logpC_points(E.B[xi], t1, T); d = (lq - lc) / LN2
    Xc = sample_meanfield(t1, T, N_MC, rng=rng); ic = E.idx(Xc); lc2 = logpC_points(Xc, t1, T); lq2 = np.log(np.maximum(pQ[ic], 1e-300)); d2 = (lc2 - lq2) / LN2
    tv = np.maximum(0, 1 - np.exp(lc - lq)); hh = 1 - np.exp(0.5 * (lc - lq))
    se = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v)))
    return {"KL_QC": float(d.mean()), "KL_QC_se": se(d), "KL_CQ": float(d2.mean()), "KL_CQ_se": se(d2), "TVD": float(tv.mean()), "TVD_se": se(tv), "H2": float(hh.mean()), "H2_se": se(hh), "method": "mc"}, None

# ---------------- NADE (autoregressive) ----------------
def nade_logp(P, X):
    W, c, V, b = P; C = X[:, :, None] * W.T[None]; Hh = jax.nn.sigmoid(c + jnp.cumsum(C, 1) - C)
    lg = jnp.einsum("bnh,nh->bn", Hh, V) + b
    return jnp.sum(X * jax.nn.log_sigmoid(lg) + (1 - X) * jax.nn.log_sigmoid(-lg), 1)
def fit_nade(X, seed, H=64, lr=3e-3, bs=512, max_epochs=300, patience=15):
    X = np.asarray(X, float); rng = np.random.default_rng(seed); perm = rng.permutation(len(X)); nv = max(len(X) // 10, 1)
    Xv, Xt = jnp.array(X[perm[:nv]]), X[perm[nv:]]; n = X.shape[1]; k = jax.random.split(jax.random.PRNGKey(seed), 2)
    P = [0.01 * jax.random.normal(k[0], (H, n)), jnp.zeros(H), 0.01 * jax.random.normal(k[1], (n, H)), jnp.zeros(n)]
    opt = optax.adam(lr); st = opt.init(P)
    @jax.jit
    def step(P, st, xb):
        l, g = jax.value_and_grad(lambda P: -jnp.mean(nade_logp(P, xb)))(P); u, st = opt.update(g, st); return optax.apply_updates(P, u), st, l
    vl = jax.jit(lambda P: -jnp.mean(nade_logp(P, Xv)))
    best, bestP, bad = np.inf, P, 0
    for ep in range(max_epochs):
        o = rng.permutation(len(Xt))
        for i in range(0, len(Xt) - bs + 1, bs): P, st, _ = step(P, st, jnp.array(Xt[o[i:i + bs]]))
        v = float(vl(P))
        if v < best - 1e-5: best, bestP, bad = v, P, 0
        else:
            bad += 1
            if bad >= patience: break
    return bestP
def nade_full(P, E):
    lp = np.concatenate([np.asarray(nade_logp(P, jnp.array(E.B[i:i + 32768], float))) for i in range(0, E.N, 32768)]); p = np.exp(lp)
    assert abs(p.sum() - 1) < 1e-6, p.sum(); return p

def learners_from_shots(E, pQ, rng, seed):
    shots = E.B[rng.choice(E.N, size=N_SHOT, p=pQ)]
    pe = np.bincount(E.idx(shots), minlength=E.N) / N_SHOT
    return {"maxent2_shots": fit_maxent2(E, pe), "nade_shots": nade_full(fit_nade(shots, seed), E)}

def run_trained():
    files = sorted(glob.glob(A + "f5b/params_genomic_n*_w2_lr0.003_it10000_ind.npy")); assert files
    out = A + "f16_kl_trained.json"; res = json.load(open(out)) if len(sys.argv) > 2 and sys.argv[2] == "resume" else {}
    Xtr_all = pd.read_csv(ROOT + "/data/genomic/train_ind.csv", header=None).to_numpy(int)
    Xte_all = pd.read_csv(ROOT + "/data/genomic/test_ind.csv", header=None).to_numpy(int)
    for f in files:
        tag = f.split("params_genomic_")[1][:-4]
        if tag in res: continue
        meta = json.load(open(f.replace("params_genomic_", "genomic_").replace(".npy", ".json"))); n, off, seed = meta["n"], meta["offset"], meta["seed"]
        t0 = time.time(); th = np.load(f); gl = gates(n, 2); assert len(th) == len(gl); E = Exact(n); pQ = E.iqp_probs(th, gl); t1, T = split(th, n)
        rng = np.random.default_rng(1000 + seed)
        r, pC = circuit_vs_sampler(E, pQ, t1, T, rng, exact=n <= NEXACT); r.update({"n": n, "seed": seed, "H_Q": float(-(pQ[pQ > 0] * np.log2(pQ[pQ > 0])).sum())})
        a_tr = float(np.mean([a_of_sigma(x) for x in meta["sig"]])); r["a_train"] = a_tr
        L = learners_from_shots(E, pQ, rng, seed)
        circ = {"meanfield": pC, **L} if pC is not None else dict(L)
        r["vs_circuit"] = {k: dist_metrics(E, pQ, q, a_tr) for k, q in circ.items()}   # KL_pq = KL(p_Q || model)
        Xtr, Xte = Xtr_all[:, off:off + n], Xte_all[:, off:off + n]; it = E.idx(Xte); pte = np.bincount(it, minlength=E.N) / len(Xte)
        pe = np.bincount(E.idx(Xtr), minlength=E.N) / len(Xtr)
        nll = lambda lp: float(-np.mean(lp) / LN2)
        models = {"IQP": pQ, "maxent2_data": fit_maxent2(E, pe), "nade_data": nade_full(fit_nade(Xtr, seed), E)}
        if pC is not None: models["meanfield"] = pC
        r["vs_data"] = {}
        for k, q in models.items():
            d = {"NLL_test": nll(np.log(np.maximum(q[it], 1e-300))), "TVD_test": 0.5 * float(np.abs(q - pte).sum()), "MMD2_atrain": mmd2_a(E, q, pte, a_tr)}
            for a in A_GRID: d[f"MMD2_a{a}"] = mmd2_a(E, q, pte, a)
            r["vs_data"][k] = d
        if pC is None: r["vs_data"]["meanfield"] = {"NLL_test": nll(logpC_points(Xte, t1, T))}
        assert abs(r["vs_data"]["IQP"]["NLL_test"] - meta["IQP_trained"]["test_NLL_bits"]) < 1e-6
        r["sec"] = time.time() - t0; res[tag] = r
        print(tag, "n", n, "circ:", {m: {k: round(v, 4) for k, v in d.items() if k in ("KL_pq", "TVD", "MMD2_a0.5")} for m, d in r["vs_circuit"].items()},
              "sampler KL", round(r["KL_QC"], 4), "data NLL:", {m: round(d["NLL_test"], 3) for m, d in r["vs_data"].items()}, f"{r['sec']:.0f}s", flush=True)
        json.dump(res, open(out, "w"), indent=1)

def run_synthetic():
    out = A + "f16_kl_synthetic.json"; res = []
    for c in [0.33, 0.52, 0.77]:
        for n in [8, 12, 16, 20]:
            for seed in range(3):
                rng = np.random.default_rng(seed); G = np.triu(rng.normal(0, c / np.sqrt(n), (n, n)), 1); T = G + G.T; t1 = rng.uniform(-np.pi, np.pi, n)
                E = Exact(n); th = np.concatenate([t1, T[np.triu_indices(n, 1)]]); pQ = E.iqp_probs(th, gates(n, 2))
                r, _ = circuit_vs_sampler(E, pQ, t1, T, rng, exact=n <= NEXACT); r.update({"c": c, "n": n, "seed": seed}); res.append(r)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
                json.dump(res, open(out, "w"), indent=1)

def check_mc():
    """MC estimator vs exact at n = 12 on a trained model."""
    f = sorted(glob.glob(A + "f5b/params_genomic_n12_s0_w2_lr0.003_it10000_ind.npy"))[0]; th = np.load(f); n = 12
    E = Exact(n); pQ = E.iqp_probs(th, gates(n, 2)); t1, T = split(th, n); rng = np.random.default_rng(7)
    ex, _ = circuit_vs_sampler(E, pQ, t1, T, rng, exact=True); mc, _ = circuit_vs_sampler(E, pQ, t1, T, rng, exact=False)
    for k in ["KL_QC", "KL_CQ", "TVD"]: assert abs(ex[k] - mc[k]) < 4 * mc[k + "_se"] + 1e-3, (k, ex[k], mc[k], mc[k + "_se"])
    print("mc check ok", {k: round(ex[k], 4) for k in ["KL_QC", "KL_CQ", "TVD"]}, {k: round(mc[k], 4) for k in ["KL_QC", "KL_CQ", "TVD"]}, flush=True)

if __name__ == "__main__":
    check_mc()
    {"trained": run_trained, "synthetic": run_synthetic}[sys.argv[1]]()
