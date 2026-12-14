import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, jax, jax.numpy as jnp, optax
jax.config.update("jax_enable_x64", True)
class Exact:
    def __init__(self, n):
        self.n = n; self.N = 2 ** n
        self.B = ((np.arange(self.N)[:, None] >> np.arange(n)[::-1]) & 1).astype(np.int8)
        self.popc = self.B.sum(1)
    def wht(self, v):
        v = np.array(v).copy(); h = 1
        while h < self.N:
            v = v.reshape(-1, 2, h); a, b = v[:, 0, :].copy(), v[:, 1, :].copy(); v[:, 0, :], v[:, 1, :] = a + b, a - b; v = v.reshape(-1); h *= 2
        return v
    def iqp_probs(self, th, gl, spin_sym=False):
        f = np.zeros(self.N)
        for t, g in zip(th, gl):
            par = np.bitwise_xor.reduce(self.B[:, list(g)], axis=1); f += t * (1 - 2 * par.astype(float))
        amp0 = np.exp(-1j * f) / np.sqrt(self.N)
        if spin_sym: amp0 = amp0 * np.sqrt(2) * (self.popc % 2 == 0)
        p = np.abs(self.wht(amp0) / np.sqrt(self.N)) ** 2; assert abs(p.sum() - 1) < 1e-8; return p
    def w(self, s):
        a = (1 - np.exp(-1 / (2 * s ** 2))) / 2; return a ** self.popc * (1 - a) ** (self.n - self.popc)
    def mmd2(self, p, q, sig):
        d = self.wht(p) - self.wht(q); return float(np.mean([(self.w(s) * d ** 2).sum() for s in sig]))
    def idx(self, X): return (X.astype(np.int64) * (1 << np.arange(self.n)[::-1])).sum(1)
    def empirical(self, X): c = np.bincount(self.idx(X), minlength=self.N).astype(float); return c / c.sum()
    def fit_mixture(self, target, K, sig, steps=2000, seed=0, lr=0.05):
        Bj = jnp.array(self.B, dtype=jnp.float64); mu_t = jnp.array(self.wht(target)); ws = [jnp.array(self.w(s)) for s in sig]; N = self.N
        def q_of(par):
            pi = jax.nn.softmax(par["a"]); pr = jnp.clip(jax.nn.sigmoid(par["l"]), 1e-12, 1 - 1e-12)
            return (jnp.exp(Bj @ jnp.log(pr).T + (1 - Bj) @ jnp.log1p(-pr).T) * pi[None]).sum(-1)
        def wj(v):
            h = 1
            while h < N:
                v = v.reshape(-1, 2, h); v = jnp.stack([v[:, 0] + v[:, 1], v[:, 0] - v[:, 1]], 1).reshape(-1); h *= 2
            return v
        def loss(par):
            d = wj(q_of(par)) - mu_t; return sum((w * d ** 2).sum() for w in ws) / len(ws)
        par = {"a": jnp.zeros(K), "l": jax.random.normal(jax.random.PRNGKey(seed), (K, self.n)) * 2}
        opt = optax.adam(lr); st = opt.init(par); g = jax.jit(jax.value_and_grad(loss))
        for t in range(steps):
            l, gr = g(par); up, st = opt.update(gr, st); par = optax.apply_updates(par, up)
        return np.asarray(q_of(par))
def tvd(p, q): return 0.5 * float(np.abs(p - q).sum())
def kl(p, q): m = p > 0; return float((p[m] * np.log(p[m] / np.maximum(q[m], 1e-300))).sum())
def H(p): m = p > 0; return float(-(p[m] * np.log2(p[m])).sum())

def fit_maxent2(E, target, steps=3000, lr=0.05):
    """Pairwise max-entropy (Ising) model matching target's 1- and 2-body moments (convex dual)."""
    Zs = jnp.array(1 - 2 * E.B.astype(float)); n = E.n
    iu = np.triu_indices(n, 1); F = jnp.concatenate([Zs, Zs[:, iu[0]] * Zs[:, iu[1]]], 1)   # (N, n + n(n-1)/2)
    mu = jnp.array(target) @ F
    def dual(lam): return jax.scipy.special.logsumexp(F @ lam) - lam @ mu
    lam = jnp.zeros(F.shape[1]); opt = optax.adam(lr); st = opt.init(lam); g = jax.jit(jax.value_and_grad(dual))
    for t in range(steps):
        l, gr = g(lam); up, st = opt.update(gr, st); lam = optax.apply_updates(lam, up)
    lq = F @ lam; q = jnp.exp(lq - jax.scipy.special.logsumexp(lq)); return np.asarray(q)
def fourier_alignment(E, p_model, p_true, kmax=None):
    """Per Fourier weight k: cosine(mu_model, mu_true) and L2 error contributions sum_{|S|=k}(mu_m-mu_t)^2 vs sum mu_t^2."""
    mm, mt = E.wht(p_model), E.wht(p_true); out = {}
    for k in range(1, (kmax or E.n) + 1):
        s = E.popc == k; a, b = mm[s], mt[s]
        out[k] = {"cos": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300)), "err2": float(((a - b) ** 2).sum()),
                  "true2": float((b ** 2).sum()), "model2": float((a ** 2).sum())}
    return out
