"""F17 (GPU): the Bernoulli-mixture spoofer of Crognaletti et al. (arXiv:2612.00529, Table I hyperparameters, re-implemented)
fitted on one GPU, with the same procedure as f17_mixture.py (pool of 1e6 exact circuit moments per bandwidth, 5000 Adam steps
of 5000 subsets per bandwidth, m = 1e4 components); also times both samplers on the GPU. Accuracy is evaluated on CPU from the
saved logits by f17_eval.py with the estimator of f10/f10b.
Usage: python f17_gpu.py <dataset> <params.npy> [quick]"""
import os, sys, json, time, numpy as np, torch
ds, pfile = sys.argv[1], sys.argv[2]; QUICK = len(sys.argv) > 3 and sys.argv[3] == "quick"
SCHED = {"genomic-805": [10.0, 7.7, 5.4], "MNIST": [9.8, 7.4, 5.4]}; N = {"genomic-805": 805, "MNIST": 784}
M_COMP, POOL, STEPS, BATCH, LR, INIT_VAR, KPOOL = 10000, 10 ** 6, 5000, 5000, 0.1, 0.1, 14
if QUICK: M_COMP, POOL, STEPS, BATCH = 1000, 20000, 50, 1000
NSAMP = 10 ** 6
dev = torch.device("cuda"); f64 = torch.float64
th = np.load(pfile); n = N[ds]; assert th.shape == (n + n * (n - 1) // 2,)
iu = np.triu_indices(n, 1); Tn = np.zeros((n, n)); Tn[iu] = th[n:]; Tn = Tn + Tn.T
t1 = torch.tensor(th[:n], dtype=f64, device=dev); T = torch.tensor(Tn, dtype=f64, device=dev)
def a_of(s): return (1 - np.exp(-1 / (2 * s * s))) / 2
def sync(): torch.cuda.synchronize()


def muQ_batch(Sb):  # (B, k) long, exact circuit moments, Lemma 1
    B, k = Sb.shape
    if k == 0: return torch.ones(B, dtype=f64, device=dev)
    Z = (1 - 2 * ((torch.arange(2 ** k, device=dev)[:, None] >> torch.arange(k, device=dev)) & 1)).to(f64)
    ph = torch.cos(2 * t1[Sb] @ Z.T)
    C = torch.cos(2 * torch.matmul(Z[None], T[Sb]))
    C.scatter_(2, Sb[:, None, :].expand(B, 2 ** k, k), 1.)
    return (ph * C.prod(-1)).mean(-1)


def make_pool(g, a):
    msk = (torch.rand(int(POOL * 1.02) + 1000, n, generator=g, device=dev) < a); k = msk.sum(1); drop = float((k > KPOOL).float().mean())
    msk = msk[k <= KPOOL][:POOL]; assert len(msk) == POOL; k = msk.sum(1)
    Ppad = torch.full((POOL, KPOOL), n, dtype=torch.long, device=dev); mu = torch.empty(POOL, dtype=f64, device=dev)
    for kk in torch.unique(k).tolist():
        ii = torch.nonzero(k == kk).squeeze(1); S = torch.nonzero(msk[ii])[:, 1].reshape(len(ii), kk)
        Ppad[ii, :kk] = S; ch = max(1, int(1.6e8 // (2 ** kk * n)))
        for s in range(0, len(ii), ch): mu[ii[s:s + ch]] = muQ_batch(S[s:s + ch])
    return Ppad, mu, drop


def mix_terms(lam):
    p = torch.sigmoid(lam); u = 1 - 2 * p; u = torch.where(u.abs() < 1e-6, torch.where(u < 0, -1e-6, 1e-6), u)
    return p, u


def train(lam, Ppad, mu, g, steps, log):
    opt = torch.optim.Adam([lam], lr=LR); hist = []
    for t in range(1, steps + 1):
        idx = torch.randint(POOL, (BATCH,), generator=g, device=dev)
        M = torch.zeros(BATCH, n + 1, device=dev); M.scatter_(1, Ppad[idx], 1.); M = M[:, :n]
        _, u = mix_terms(lam); L = torch.log(u.abs()); neg = (u < 0).float()
        s = M @ L; cnt = M @ neg; e = (1 - 2 * torch.remainder(torch.round(cnt), 2)) * torch.exp(s)
        loss = ((e.mean(1) - mu[idx].float()) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if t % max(1, steps // 10) == 0: hist.append((t, float(loss))); log(f"  step {t} loss {float(loss):.3e}")
    return hist


log = lambda x: print(x, flush=True)
res = {"dataset": ds, "n": n, "M_COMP": M_COMP, "POOL": POOL, "STEPS": STEPS, "BATCH": BATCH, "quick": QUICK,
       "machine": torch.cuda.get_device_name(0) + ", torch " + torch.__version__}
# mean-field sampler on GPU
T32, t132 = T.float(), t1.float(); sync(); t0 = time.perf_counter()
def mf_sample(Nn, b=65536):
    for s in range(0, Nn, b):
        z = torch.randint(0, 2, (min(b, Nn - s), n), device=dev).float() * 2 - 1
        x = torch.rand(len(z), n, device=dev) < torch.sin(t132 + z @ T32) ** 2
    return x
mf_sample(10000); sync(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
t0 = time.perf_counter(); mf_sample(NSAMP); sync(); res["mf_sample_us_gpu"] = 1e6 * (time.perf_counter() - t0) / NSAMP
res["mf_sample_peak_MB_gpu"] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
log(f"meanfield GPU sample {res['mf_sample_us_gpu']:.4f} us/sample")
# mixture fit
g = torch.Generator(device=dev); g.manual_seed(0)
mu1 = muQ_batch(torch.arange(n, device=dev)[:, None]); p1 = ((1 - mu1) / 2).clamp(1e-4, 1 - 1e-4)
lam = (torch.log(p1 / (1 - p1))[:, None] + INIT_VAR ** 0.5 * torch.randn(n, M_COMP, generator=g, device=dev, dtype=f64)).float().requires_grad_()
res["pool_s"], res["train_s"], res["hist"], res["drop"] = [], [], [], []
torch.cuda.reset_peak_memory_stats(); sync(); tall = time.perf_counter()
for s in SCHED[ds]:
    t0 = time.perf_counter(); Ppad, mu, drop = make_pool(g, a_of(s)); sync(); tp = time.perf_counter() - t0
    t0 = time.perf_counter(); hist = train(lam, Ppad, mu, g, STEPS, log); sync(); tt = time.perf_counter() - t0
    log(f" sigma {s}: pool {tp:.1f}s (drop {drop:.4f}) train {tt:.1f}s"); res["pool_s"].append(tp); res["train_s"].append(tt); res["hist"].append(hist); res["drop"].append(drop)
res["fit_total_s"] = time.perf_counter() - tall; res["fit_peak_MB_gpu"] = torch.cuda.max_memory_allocated() / 2 ** 20
del Ppad, mu
P = torch.sigmoid(lam.detach()).T.contiguous()
def mix_sample(Nn, b=65536):
    for s in range(0, Nn, b):
        r = torch.randint(M_COMP, (min(b, Nn - s),), device=dev); x = torch.rand(len(r), n, device=dev) < P[r]
    return x
mix_sample(10000); sync(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
t0 = time.perf_counter(); mix_sample(NSAMP); sync(); res["mix_sample_us_gpu"] = 1e6 * (time.perf_counter() - t0) / NSAMP
res["mix_sample_peak_MB_gpu"] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
log(f"mixture fit {res['fit_total_s']:.1f}s, GPU sample {res['mix_sample_us_gpu']:.4f} us/sample, fit peak {res['fit_peak_MB_gpu']:.0f} MB")
tag = "_quick" if QUICK else ""
np.save(f"f17gpu_lam_{ds}{tag}.npy", lam.detach().cpu().numpy()); json.dump(res, open(f"f17gpu_{ds}{tag}.json", "w"), indent=1)
