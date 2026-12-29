"""F27: k-qubit TV between circuit and sampler for dense random circuits with all gates of order 1..p, theta_g ~ N(0, c^2 (q-1)!/n^(q-1)) for order q>=2, uniform one-body angles.
Given signs outside A only c_B = sum_{g&A=B} theta_g z_{g\\A} matters; average over M signs outside A, exact inside."""
import json, itertools, math, sys, numpy as np
rng = np.random.default_rng(0); k = 4; c = .5; K = 2 ** k; R = 1. - 2 * ((np.arange(K)[:, None] >> np.arange(k)) & 1); X = (np.arange(K)[:, None] >> np.arange(k)) & 1
chi = np.array([[np.prod([R[r, i] for i in range(k) if B >> i & 1]) for B in range(K)] for r in range(K)]); size = [bin(B).count("1") for B in range(K)]
def form(m, z, q, n):              # sum over m-subsets of outside qubits of theta z..z for one tensor of iid gaussians, order-q gate
    s = c * (math.factorial(q - 1) / n ** (q - 1)) ** .5; N = z.shape[1]
    if m == 0: return np.full(len(z), rng.normal(0, s))
    if m == 1: return z @ rng.normal(0, s, N)
    if m == 2: T = np.triu(rng.normal(0, s, (N, N)), 1).astype("f4"); return np.einsum("bi,bi->b", z @ T, z)
    if m == 3:
        o = np.zeros(len(z), "f4")
        for a in range(N - 2): T = np.triu(rng.normal(0, s, (N - a - 1, N - a - 1)), 1).astype("f4"); y = z[:, a + 1:]; o += z[:, a] * np.einsum("bi,bi->b", y @ T, y)
        return o
def run(n, p, M):
    z = rng.choice([-1., 1.], (M, n - k)).astype("f4"); C = np.zeros((M, K))
    for B in range(1, K):
        t = size[B]
        if t == 1: C[:, B] += rng.uniform(-np.pi, np.pi)
        for q in range(max(2, t), p + 1): C[:, B] += form(q - t, z, q, n)
    a = np.exp(-1j * (C @ chi.T)) @ chi / K; Q = np.abs(a) ** 2; P = np.zeros((M, K))
    for s in range(K):
        h = np.stack([sum(C[:, B] * chi[s, B ^ (1 << i)] for B in range(1, K) if B >> i & 1) for i in range(k)], 1); sn = np.sin(h) ** 2; w = np.ones((M, K))
        for i in range(k): w *= np.where(X[None, :, i] == 1, sn[:, i, None], 1 - sn[:, i, None])
        P += w / K
    assert np.allclose(Q.sum(1), 1) and np.allclose(P.sum(1), 1); d = Q - P; h1, h2 = d[::2].mean(0), d[1::2].mean(0)
    return .5 * np.abs(d.mean(0)).sum(), .25 * np.abs(h1 - h2).sum()      # TV, Monte Carlo noise scale
out = {}
for p, ns, reps, M in [(2, [50, 100, 200, 400], 60, 20000), (3, [50, 100, 200, 400], 60, 80000), (4, [25, 50, 100], 40, 160000)]:
    for n in ns:
        r = np.array([run(n, p, M) for _ in range(reps)]); out[f"p{p}_n{n}"] = dict(TV=r[:, 0].mean(), se=r[:, 0].std(ddof=1) / reps ** .5, noise=r[:, 1].mean(), n_TV=n * r[:, 0].mean(), reps=reps, M=M); print(p, n, out[f"p{p}_n{n}"], flush=True)
json.dump(out, open(__file__.replace(".py", ".json"), "w"), indent=1)
