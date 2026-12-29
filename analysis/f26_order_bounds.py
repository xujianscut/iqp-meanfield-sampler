"""F26: exact check of the bounds for diagonal gates of arbitrary order (all gates on subsets g of [n], n=7, orders up to 5).
moment: |dmu(S)| <= 2 sqrt(sum_{|g&S| odd>=3} t_g^2) + 2 sum_{|g&S|>=2} |g&S| t_g^2
local : TV_A <= sqrt(sum_{odd>=3} t^2) + (1+3^d)/2 sum_{even>=2} t^2 + (1+sqrt3)/2 sum_{>=2}|g&A| t^2, d = largest even |g&A|; exact if every gate has at most one qubit in A."""
import json, itertools, numpy as np
n = 7; N = 2 ** n; X = (np.arange(N)[:, None] >> np.arange(n)) & 1; Z = 1. - 2 * X
pc = np.array([bin(i).count("1") for i in range(N)]); CH = 1. - 2 * (pc[np.arange(N)[:, None] & np.arange(N)] & 1)   # CH[x,g] = z_g
def dists(t):                       # t[g] for bitmask g
    f = CH @ t; q = np.abs(CH @ np.exp(-1j * f)) ** 2 / N ** 2; p = np.ones((N, N))
    for i in range(n):
        G = np.array([g for g in range(N) if g >> i & 1]); s = np.sin(CH[:, G ^ (1 << i)] @ t[G]) ** 2; p *= np.where(X[None, :, i] == 1, s[:, None], 1 - s[:, None])
    return q, p.mean(0)
def marg(p, A): idx = np.arange(N) & A; return np.bincount(idx, p, minlength=N)
rng = np.random.default_rng(1); rm = rt = 0; viol = 0; ex = 0; cnt = 0
for trial in range(300):
    P = rng.integers(2, 6); sc = 10 ** rng.uniform(-2.5, .3); keep = rng.random(N) < rng.choice([.1, .4, 1]); t = np.where((pc >= 2) & (pc <= P) & keep, rng.normal(0, sc, N), 0.); one = rng.uniform(-np.pi, np.pi, n) if trial % 2 else rng.normal(0, .5, n)
    for i in range(n): t[1 << i] = one[i]
    q, c = dists(t); assert abs(q.sum() - 1) < 1e-10 and abs(c.sum() - 1) < 1e-10; dm = CH @ (q - c)
    for S in range(1, N):
        k = pc[np.arange(N) & S]; t2 = t ** 2; odd = t2[(k >= 3) & (k % 2 == 1)].sum(); ev = t2[(k >= 2) & (k % 2 == 0)].sum(); w = (t2 * k)[k >= 2].sum(); act = k[(t != 0) & (k % 2 == 0)].max(initial=0)
        bm = 2 * odd ** .5 + 2 * w; bt = odd ** .5 + (1 + 3. ** act) / 2 * ev * (ev > 0) + (1 + 3 ** .5) / 2 * w; tv = .5 * np.abs(marg(q - c, S)).sum(); cnt += 1
        viol += (abs(dm[S]) > bm + 1e-10) + (tv > bt + 1e-10)
        if w > 0: rm, rt = max(rm, abs(dm[S]) / bm), max(rt, tv / bt)
        else: ex = max(ex, tv)
# visible qubits 0..2, every gate has at most one visible qubit, all angles O(1)
hid = 0
for _ in range(50):
    t = rng.uniform(-np.pi, np.pi, N); t[pc[np.arange(N) & 7] >= 2] = 0; q, c = dists(t); hid = max(hid, .5 * np.abs(marg(q - c, 7)).sum())
# single three-body gate, fields pi/4: mu_Q = sin2t, mu_C = -sin^3 2t (up to common sign)
t = np.zeros(N); t[[1, 2, 4]] = np.pi / 4; t[7] = .05; q, c = dists(t); ex3 = [float(CH[7] @ q), float(CH[7] @ c), float(np.sin(.1)), float(-np.sin(.1) ** 3)]
out = dict(cases=cnt, violations=int(viol), max_ratio_moment=float(rm), max_ratio_tv=float(rt), max_TV_when_no_internal=float(ex), hidden_max_TV=float(hid), three_body=ex3); print(out)
assert viol == 0 and hid < 1e-12 and np.allclose(ex3[:2], ex3[2:]); json.dump(out, open(__file__.replace(".py", ".json"), "w"), indent=1)
