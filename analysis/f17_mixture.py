"""F17: cost and accuracy of the trained Bernoulli-mixture spoofer of Crognaletti et al. (arXiv:2612.00529) versus the
training-free mean-field sampler, on the public genomic-805 and MNIST IQP models, on one machine.
The spoofer has no public code; it is re-implemented with the hyperparameters of its Table I: m = 1e4 product components,
logits initialised at the circuit's one-bit marginals plus Gaussian noise of variance 0.1, Adam (lr 0.1), bandwidth schedule
(genomic 10.0 -> 7.7 -> 5.4, MNIST 9.8 -> 7.4 -> 5.4), 5000 steps per bandwidth, 5000 parity subsets per step drawn from a pool of
1e6 exactly computed circuit moments per bandwidth. Gradients are analytic and the products over S are dense BLAS matmuls.
Both samplers are evaluated with the estimator of f10/f10b on the same subset draws.
Usage: python f17_mixture.py <dataset> [quick]"""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os, sys, json, time, tracemalloc, numpy as np
A = ROOT + "/analysis/"
sys.path.insert(0, A)
from iqp_io import load, CFG
from meanfield import split_params, sample_meanfield

SCHED = {"genomic-805": [10.0, 7.7, 5.4], "MNIST": [9.8, 7.4, 5.4]}
TRIPLE = {"genomic-805": [10.0187221, 7.70050841, 4.26859077], "MNIST": [9.88685997, 7.39053449, 3.38969025]}  # circuit training bandwidths
QUICK = len(sys.argv) > 2 and sys.argv[2] == "quick"
M_COMP, POOL, STEPS, BATCH, LR, INIT_VAR = 10000, 10 ** 6, 5000, 5000, 0.1, 0.1
if QUICK: M_COMP, POOL, STEPS, BATCH = 1000, 20000, 50, 1000
KPOOL = 14                     # exact pool moments up to |S| = 14 (larger subsets are dropped; fraction recorded)
KMAX_EXACT, MC, NOPS = 14, 8192, (200 if QUICK else 2000)
TEST_SIG = [float(s) for s in range(4, 16)]
NSAMP = 20000 if QUICK else 200000


def a_of(s): return (1 - np.exp(-1 / (2 * s * s))) / 2


def muQ_batch(Sb, t1, T):
    """Exact circuit moments for a batch of subsets of equal size k (rows of Sb), Lemma 1: O(2^k k n) each."""
    B, k = Sb.shape
    if k == 0: return np.ones(B)
    Z = (1 - 2 * ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1)).astype(float)
    ph = np.cos(2 * t1[Sb] @ Z.T)                                    # (B, 2^k)
    C = np.cos(2 * np.matmul(Z[None], T[Sb]))                        # (B, 2^k, n)
    C[np.arange(B)[:, None, None], np.arange(2 ** k)[None, :, None], Sb[:, None, :]] = 1.
    return (ph * C.prod(-1)).mean(-1)


_W = {}
def _winit(t1, T): _W["t1"], _W["T"] = t1, T
def _wjob(S): return muQ_batch(S, _W["t1"], _W["T"])
NPROC = int(os.environ.get("F17_PROCS", "7"))


def make_pool(rng, a, n, t1, T, pool):
    rows, ks = [], []
    while sum(len(r) for r in rows) < POOL:
        msk = rng.random((min(50000, POOL), n)) < a; k = msk.sum(1); keep = k <= KPOOL
        rows.append(msk[keep]); ks.append(k)
    msk = np.concatenate(rows)[:POOL]; kall = np.concatenate(ks); drop = float((kall > KPOOL).mean())
    k = msk.sum(1); Ppad = -np.ones((POOL, KPOOL), np.int16); mu = np.empty(POOL)
    for kk in np.unique(k):
        ii = np.flatnonzero(k == kk); S = np.nonzero(msk[ii])[1].reshape(len(ii), kk)
        Ppad[ii, :kk] = S
        ch = max(1, int(4e6 // (2 ** kk * n))); starts = list(range(0, len(ii), ch))
        for s, v in zip(starts, pool.map(_wjob, [S[s:s + ch] for s in starts], chunksize=max(1, len(starts) // (4 * NPROC)))): mu[ii[s:s + ch]] = v
    return Ppad, mu, drop


def batch_matrix(Pb, n):
    v = Pb >= 0; M = np.zeros((len(Pb), n), np.float32); M[np.nonzero(v)[0], Pb[v]] = 1.; return M


def mix_terms(lam):
    p = 1 / (1 + np.exp(-lam)); u = 1 - 2 * p
    u = np.where(np.abs(u) < 1e-6, np.where(u < 0, -1e-6, 1e-6), u).astype(np.float32)
    return p, u, np.log(np.abs(u)), (u < 0).astype(np.float32)


def train(lam, Ppad, mu, rng, steps, log):
    n, m = lam.shape; mo = np.zeros_like(lam); ve = np.zeros_like(lam); b1, b2, eps = 0.9, 0.999, 1e-8; hist = []
    for t in range(1, steps + 1):
        idx = rng.integers(len(mu), size=BATCH); M = batch_matrix(Ppad[idx], n); tgt = mu[idx].astype(np.float32)
        p, u, L, neg = mix_terms(lam)
        with np.errstate(all="ignore"):
            s = M @ L; cnt = M @ neg
        e = (1 - 2 * (np.rint(cnt) % 2)) * np.exp(s); r = e.mean(1) - tgt; loss = float(np.mean(r * r))
        G = (2 * r / BATCH)[:, None] * e / m
        with np.errstate(all="ignore"):
            dL = M.T @ G
        g = dL * (-2 * p * (1 - p) / u)
        assert np.all(np.isfinite(g)), "non-finite gradient"
        mo = b1 * mo + (1 - b1) * g; ve = b2 * ve + (1 - b2) * g * g
        lam -= (LR * (mo / (1 - b1 ** t)) / (np.sqrt(ve / (1 - b2 ** t)) + eps)).astype(np.float32)
        if t % max(1, steps // 10) == 0: hist.append((t, loss)); log(f"  step {t} loss {loss:.3e}")
    return lam, hist


def mu_mix(S, lam):
    _, u, _, _ = mix_terms(lam); return float(np.prod(u[S].astype(float), axis=0).mean())


def mom(S, t1, T, rng):          # identical to f10/f10b
    k = len(S); out = np.ones(T.shape[0], bool); out[S] = False
    Z = (1 - 2 * ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1)) if k <= KMAX_EXACT else rng.choice([-1, 1], (MC, k))
    q = np.cos(2 * Z @ t1[S]) * np.prod(np.cos(2 * Z @ T[np.ix_(S, out)]), axis=1)
    inner = np.prod(np.cos(2 * Z @ T[np.ix_(S, S)]), axis=1)
    D = q * (1 - inner); mq, d = q.mean(), D.mean(); exact = k <= KMAX_EXACT
    vD = 0. if exact else D.var(ddof=1) / len(D); vq = 0. if exact else q.var(ddof=1) / len(q)
    return mq, vq, d * d - vD


def evaluate(sigmas, t1, T, lam, seed):
    rng = np.random.default_rng(seed); n = len(t1); out = {}
    for s in sigmas:
        a = a_of(s); dC, dM = [], []
        for _ in range(NOPS):
            S = np.flatnonzero(rng.random(n) < a)
            if len(S) == 0: dC.append(0.); dM.append(0.); continue
            mq, vq, d2 = mom(S, t1, T, rng); dC.append(d2); dM.append((mq - mu_mix(S, lam)) ** 2 - vq)
        out[f"{s:.4g}"] = {"meanfield": float(np.mean(dC)), "meanfield_se": float(np.std(dC) / np.sqrt(NOPS)),
                           "mixture": float(np.mean(dM)), "mixture_se": float(np.std(dM) / np.sqrt(NOPS)),
                           "frac_mixture_better": float(np.mean(np.array(dM) < np.array(dC)))}
    return out


def sample_mixture(lam, N, rng, batch=4096):
    p = 1 / (1 + np.exp(-lam.astype(float))); n, m = p.shape; P = p.T.copy(); out = np.empty((N, n), np.uint8)
    for s in range(0, N, batch):
        b = min(batch, N - s); r = rng.integers(m, size=b); out[s:s + b] = rng.random((b, n)) < P[r]
    return out


if __name__ == "__main__":
    ds = sys.argv[1]; assert ds in SCHED, ds
    n, w = CFG[ds]; th = np.asarray(load(f"IqpSimulator_{ds}")); assert len(th) == n + n * (n - 1) // 2
    logf = open(A + f"f17_{ds}{'_quick' if QUICK else ''}.log", "w")
    def log(x): print(x, flush=True); logf.write(x + "\n"); logf.flush()
    res = {"dataset": ds, "n": n, "M_COMP": M_COMP, "POOL": POOL, "STEPS": STEPS, "BATCH": BATCH, "quick": QUICK,
           "machine": "Apple M4 Pro, numpy + Accelerate (float32 training, float64 moments); env VECLIB_MAXIMUM_THREADS / F17_PROCS give the cores used", "threads": os.environ.get("VECLIB_MAXIMUM_THREADS", "all")}
    # ---- mean-field sampler: "fitting" = unpacking the trained parameters
    t0 = time.perf_counter(); t1, T = split_params(th, n); res["mf_prepare_s"] = time.perf_counter() - t0
    sample_meanfield(t1, T, 1000, rng=0)                     # warm-up
    t0 = time.perf_counter(); X = sample_meanfield(t1, T, NSAMP, rng=1); res["mf_sample_us"] = 1e6 * (time.perf_counter() - t0) / NSAMP
    res["mf_param_floats"] = int(n + n * (n - 1) // 2); res["mf_param_MB_f64"] = res["mf_param_floats"] * 8 / 2 ** 20
    tracemalloc.start(); sample_meanfield(t1, T, 4096, rng=2); res["mf_sample_peak_MB"] = tracemalloc.get_traced_memory()[1] / 2 ** 20; tracemalloc.stop()
    log(f"{ds} meanfield prepare {res['mf_prepare_s']:.4f}s sample {res['mf_sample_us']:.2f}us/sample")
    # ---- mixture spoofer
    rng = np.random.default_rng(0)
    mu1 = muQ_batch(np.arange(n)[:, None], t1, T); p1 = np.clip((1 - mu1) / 2, 1e-4, 1 - 1e-4)
    lam = (np.log(p1 / (1 - p1))[:, None] + rng.normal(0, np.sqrt(INIT_VAR), (n, M_COMP))).astype(np.float32)
    res["pool_s"], res["train_s"], res["pool_drop_frac"], res["hist"] = [], [], [], []
    import multiprocessing as mp
    pool = mp.get_context("spawn").Pool(NPROC, initializer=_winit, initargs=(t1, T)); res["pool_procs"] = NPROC
    for s in SCHED[ds]:
        t0 = time.perf_counter(); Ppad, mu, drop = make_pool(rng, a_of(s), n, t1, T, pool); tp = time.perf_counter() - t0
        log(f" sigma {s}: pool {POOL} exact moments {tp:.1f}s (dropped |S|>{KPOOL}: {drop:.4f})")
        t0 = time.perf_counter(); lam, hist = train(lam, Ppad, mu, rng, STEPS, log); tt = time.perf_counter() - t0
        log(f" sigma {s}: train {tt:.1f}s"); res["pool_s"].append(tp); res["train_s"].append(tt); res["pool_drop_frac"].append(drop); res["hist"].append(hist)
        res["pool_MB"] = (Ppad.nbytes + mu.nbytes) / 2 ** 20
    pool.close()
    tracemalloc.start(); train(lam.copy(), Ppad, mu, np.random.default_rng(9), 3, lambda x: None); res["train_peak_MB"] = tracemalloc.get_traced_memory()[1] / 2 ** 20; tracemalloc.stop()
    res["mix_param_floats"] = int(n * M_COMP); res["mix_param_MB_f32"] = n * M_COMP * 4 / 2 ** 20
    sample_mixture(lam, 1000, np.random.default_rng(0))
    t0 = time.perf_counter(); Y = sample_mixture(lam, NSAMP, np.random.default_rng(1)); res["mix_sample_us"] = 1e6 * (time.perf_counter() - t0) / NSAMP
    tracemalloc.start(); sample_mixture(lam, 4096, np.random.default_rng(2)); res["mix_sample_peak_MB"] = tracemalloc.get_traced_memory()[1] / 2 ** 20; tracemalloc.stop()
    np.save(A + f"f17_lam_{ds}{'_quick' if QUICK else ''}.npy", lam)
    log(f"{ds} mixture pool {sum(res['pool_s']):.1f}s train {sum(res['train_s']):.1f}s sample {res['mix_sample_us']:.2f}us/sample")
    # ---- accuracy, same subset draws for both samplers
    t0 = time.perf_counter()
    res["mmd2_test_grid"] = evaluate(TEST_SIG, t1, T, lam, seed=0)
    res["mmd2_circuit_bandwidths"] = evaluate(TRIPLE[ds], t1, T, lam, seed=1)
    res["eval_s"] = time.perf_counter() - t0
    for key in ["mmd2_test_grid", "mmd2_circuit_bandwidths"]:
        for s, v in res[key].items(): log(f" {key} sigma {s}: meanfield {v['meanfield']:.3e} mixture {v['mixture']:.3e}")
    json.dump(res, open(A + f"f17_{ds}{'_quick' if QUICK else ''}.json", "w"), indent=1)
