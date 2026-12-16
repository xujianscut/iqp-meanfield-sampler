"""Exact check of Corollary 4 (Supplemental Material S6): light-cone bound for multi-step conditional generation.

Step t draws x_{V_t} from an IQP circuit whose angles depend on earlier bits through windows N(i); P_R replaces the
steps in R by the mean-field sampler with the same angles. Corollary 4:
    TV(P_empty^A, P_R^A) <= c0 * sum_{t in R} E_{x ~ P_R} F^{(t)}_{K_t}(x_{<t}),  F_B = sum_{i<j in B} theta_ij^2,
with K the light cone of A (closure of A under i -> N(i)). Both checks enumerate all outputs exactly.

1. Two steps, |V_1| = 4 (unconditional circuit), |V_2| = 5, each i in V_2 has a window of two bits of V_1,
   theta_i linear in x_{N(i)}, theta_ij linear in x_{N(i) & N(j)}; R = {1, 2}; 400 instances, A in V_2 of size 2 or 3.
2. Three steps on 18 bits in blocks of three (block k generated at step k mod 3); a block of step t >= 2 has as window
   the earlier-step bits within three positions of the block; all angles of the block are linear in the window signs;
   R = {2, 3}. Also checks that the generator restricted to K reproduces the exact marginal on K.

Usage: python analysis/f22_multistep_lightcone.py   (numpy only, about a minute; writes f22_multistep_lightcone.json)
"""
import json
import os
import numpy as np

C0 = (1 + np.sqrt(15)) / 2 + 1 + np.sqrt(3)
HERE = os.path.dirname(os.path.abspath(__file__))
np.seterr(all="ignore")   # spurious matmul warnings of some BLAS builds; outputs are asserted finite


def bits(k):
    return ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1).astype(np.int64)


def sym_T(theta2, b):
    iu = np.triu_indices(b, 1)
    T = np.zeros(theta2.shape[:-1] + (b, b))
    T[..., iu[0], iu[1]] = theta2
    T[..., iu[1], iu[0]] = theta2
    return T


def _tables(b):
    Bz = bits(b)
    Z = 1.0 - 2 * Bz
    iu = np.triu_indices(b, 1)
    return Z, Z[:, iu[0]] * Z[:, iu[1]], 1.0 - 2 * ((Bz @ Bz.T) % 2)


def iqp_dist(theta1, theta2, b):
    """Exact circuit output distribution over 2^b outcomes (outcome index = sum_i x_i 2^i)."""
    Z, Zp, chi = _tables(b)
    ph = theta1 @ Z.T + theta2 @ Zp.T
    re = np.cos(ph) @ chi.T / (1 << b)
    im = -np.sin(ph) @ chi.T / (1 << b)
    p = re ** 2 + im ** 2
    assert np.isfinite(p).all()
    return p


def mf_dist(theta1, theta2, b):
    """Exact mean-field distribution: z uniform, x_i ~ Bern(sin^2(theta_i + sum_j theta_ij z_j))."""
    Z, _, _ = _tables(b)
    h = theta1[..., None, :] + np.einsum("...ij,zj->...zi", sym_T(theta2, b), Z)
    p1 = np.sin(h) ** 2
    X = bits(b)
    q = np.prod(np.where(X[None, :, :] == 1, p1[..., :, None, :], 1 - p1[..., :, None, :]), axis=-1)
    p = q.mean(-2)
    assert np.isfinite(p).all()
    return p


def marginal(X, p, idx):
    code = (X[:, idx] << np.arange(len(idx))).sum(1)
    return np.bincount(code, weights=p, minlength=1 << len(idx))


# ---------------------------------------------------------------- check 1: two steps, 4 + 5 bits
def check_two_step(n_inst=400, seed=0):
    n1, n2 = 4, 5
    B1, B2 = bits(n1), bits(n2)
    iu1, iu2 = np.triu_indices(n1, 1), np.triu_indices(n2, 1)
    rng = np.random.default_rng(seed)
    res = []
    for it in range(n_inst):
        scale = [0.02, 0.05, 0.1, 0.3][it % 4]
        t1, t11 = rng.uniform(0, np.pi, n1), rng.normal(0, 0.6, len(iu1[0]))
        N = [sorted(rng.choice(n1, 2, replace=False)) for _ in range(n2)]
        a, c = rng.uniform(0, np.pi, n2), rng.normal(0, 0.8, (n2, n1))
        d, e = rng.normal(0, scale, len(iu2[0])), rng.normal(0, scale, (len(iu2[0]), n1))
        for i in range(n2):
            c[i, [k for k in range(n1) if k not in N[i]]] = 0
        for p, (i, j) in enumerate(zip(*iu2)):
            e[p, [k for k in range(n1) if k not in set(N[i]) & set(N[j])]] = 0
        A = sorted(rng.choice(n2, rng.integers(2, 4), replace=False).tolist())
        q1, m1 = iqp_dist(t1, t11, n1), mf_dist(t1, t11, n1)
        PQ = np.zeros((2 ** n1, 2 ** n2))
        PC = np.zeros_like(PQ)
        F2 = 0.0
        for k, x1 in enumerate(B1):
            s = 1 - 2 * x1
            th1, th2 = a + c @ s, d + e @ s
            PQ[k] = q1[k] * iqp_dist(th1, th2, n2)
            PC[k] = m1[k] * mf_dist(th1, th2, n2)
            T = sym_T(th2, n2)
            F2 += m1[k] * sum(T[i, j] ** 2 for x, i in enumerate(A) for j in A[x + 1:])   # E under P_C
        tv = 0.5 * np.abs(marginal(B2, PQ.sum(0), A) - marginal(B2, PC.sum(0), A)).sum()
        K1 = sorted(set(k for i in A for k in N[i]))                                       # K_1 = N(A)
        T1 = sym_T(t11, n1)
        F1 = sum(T1[i, j] ** 2 for x, i in enumerate(K1) for j in K1[x + 1:])
        res.append((tv, C0 * (F1 + F2)))
    res = np.array(res)
    ratio = res[:, 0] / res[:, 1]
    return dict(instances=len(res), violations=int((res[:, 0] > res[:, 1] + 1e-12).sum()),
                max_ratio=float(ratio.max()), median_ratio=float(np.median(ratio)))


# ---------------------------------------------------------------- check 2: three steps, 18 bits, blocks of 3
class Blocks:
    def __init__(self, n=18, b=3, T=3, w=3):
        self.n, self.b, self.T = n, b, T
        nb = n // b
        self.sites = np.arange(n).reshape(nb, b)
        colour = np.arange(nb) % T
        self.group = np.repeat(colour, b)
        self.bid = np.repeat(np.arange(nb), b)
        self.steps = []
        for t in range(T):
            ids = np.flatnonzero(colour == t)
            ctx = None
            if t > 0:
                rows = [[x for x in range(self.sites[k].min() - w, self.sites[k].max() + w + 1)
                         if 0 <= x < n and self.group[x] < t] for k in ids]
                ctx = np.full((len(rows), max(len(r) for r in rows)), -1)
                for i, r in enumerate(rows):
                    ctx[i, :len(r)] = r
            self.steps.append(dict(ids=ids, ctx=ctx))
        self.window = {int(bid): (set() if st["ctx"] is None else set(int(x) for x in st["ctx"][k] if x >= 0))
                       for st in self.steps for k, bid in enumerate(st["ids"])}

    def lightcone(self, A):
        K = set(int(a) for a in A)
        for t in range(self.T - 1, 0, -1):                 # windows of step t lie in earlier steps
            for i in [i for i in K if self.group[i] == t]:
                K |= self.window[int(self.bid[i])]
        return K


def make_instance(g, rng, scale):
    b = g.b
    P = b * (b - 1) // 2
    par = {}
    for t, st in enumerate(g.steps):
        for k, bid in enumerate(st["ids"]):
            if t == 0:
                par[bid] = (rng.uniform(0, np.pi, b), rng.normal(0, 0.6, P), None, None, None)
            else:
                L = st["ctx"].shape[1]
                valid = st["ctx"][k] >= 0
                par[bid] = (rng.uniform(0, np.pi, b), rng.normal(0, scale, P),
                            rng.normal(0, 0.8, (b, L)) * valid, rng.normal(0, scale, (P, L)) * valid, st["ctx"][k])
    return par


def angles(par, bid, S):
    a, d, C, E, ctx = par[bid]
    if C is None:
        return np.broadcast_to(a, (len(S), len(a))), np.broadcast_to(d, (len(S), len(d)))
    w = np.where(ctx >= 0, S[:, np.where(ctx >= 0, ctx, 0)], 0.0)
    return a + w @ C.T, d + w @ E.T


def joint(g, par, R):
    """Exact joint distributions of P_empty and P_R over all 2^n strings, and theta_ij^2 per block of steps in R."""
    X = bits(g.n)
    S = 1.0 - 2 * X
    pQ, pR, F = np.ones(len(X)), np.ones(len(X)), {}
    for t, st in enumerate(g.steps):
        for bid in st["ids"]:
            t1, t2 = angles(par, bid, S)
            code = (X[:, g.sites[bid]] << np.arange(g.b)).sum(1)
            q = iqp_dist(t1, t2, g.b)[np.arange(len(X)), code]
            pQ *= q
            pR *= mf_dist(t1, t2, g.b)[np.arange(len(X)), code] if t + 1 in R else q
            if t + 1 in R:
                F[bid] = t2 ** 2
    assert abs(pQ.sum() - 1) < 1e-10 and abs(pR.sum() - 1) < 1e-10
    return X, pQ, pR, F


def restricted(g, par, K, R, quantum):
    """Generator on K alone: for each block meeting K, its kernel marginalized to K (angles from windows inside K)."""
    K = sorted(K)
    pos = {x: i for i, x in enumerate(K)}
    Y = bits(len(K))
    S = np.zeros((len(Y), g.n))
    S[:, K] = 1.0 - 2 * Y
    p = np.ones(len(Y))
    Bb = bits(g.b)
    for t, st in enumerate(g.steps):
        for bid in st["ids"]:
            s = g.sites[bid]
            inB = [i for i, x in enumerate(s) if x in pos]
            if not inB:
                continue
            assert g.window[int(bid)] <= set(K)
            t1, t2 = angles(par, bid, S)
            D = (mf_dist if (t + 1 in R and not quantum) else iqp_dist)(t1, t2, g.b)
            sub = (Bb[:, inB] << np.arange(len(inB))).sum(1)
            M = np.zeros((len(Y), 1 << len(inB)))
            for o in range(1 << g.b):
                M[:, sub[o]] += D[:, o]
            p *= M[np.arange(len(Y)), (Y[:, [pos[s[i]] for i in inB]] << np.arange(len(inB))).sum(1)]
    return p


def check_three_step(n_inst=24, sets_per_inst=12, seed=11):
    g = Blocks()
    R = {2, 3}
    iu = np.triu_indices(g.b, 1)
    rng = np.random.default_rng(seed)
    err, ratios, viol, zero_tv, sizes, nA = 0.0, [], 0, 0.0, [], 0
    for inst in range(n_inst):
        par = make_instance(g, rng, [0.02, 0.05, 0.15, 0.4][inst % 4])
        X, pQ, pR, F = joint(g, par, R)
        for _ in range(sets_per_inst):
            A = sorted(rng.choice(g.n, rng.integers(1, 4), replace=False).tolist())
            K = g.lightcone(A)
            sizes.append(len(K))
            for quantum, p in [(True, pQ), (False, pR)]:
                err = max(err, np.abs(restricted(g, par, K, R, quantum) - marginal(X, p, sorted(K))).max())
            tv = 0.5 * np.abs(marginal(X, pQ, A) - marginal(X, pR, A)).sum()
            Fx = np.zeros(len(X))                                   # sum_t F^{(t)}_{K_t}(x_{<t})
            for bid, f in F.items():
                inK = np.isin(g.sites[bid], sorted(K))
                Fx += (f * (inK[iu[0]] & inK[iu[1]])).sum(1)
            bound = C0 * (pR * Fx).sum()                            # expectation under P_R
            viol += int(tv > bound + 1e-12)
            if bound > 1e-12:
                ratios.append(tv / bound)
            else:
                zero_tv = max(zero_tv, tv)
            nA += 1
    ratios = np.array(ratios)
    return dict(sets=nA, violations=viol, max_err_restricted=float(err), mean_K=float(np.mean(sizes)),
                max_ratio=float(ratios.max()), median_ratio=float(np.median(ratios)),
                zero_bound_sets=int(nA - len(ratios)), zero_bound_max_tv=float(zero_tv))


if __name__ == "__main__":
    out = dict(two_step=check_two_step(), three_step=check_three_step())
    print(json.dumps(out, indent=1))
    assert out["two_step"]["violations"] == 0 and out["three_step"]["violations"] == 0
    assert out["three_step"]["max_err_restricted"] < 1e-12 and out["three_step"]["zero_bound_max_tv"] < 1e-12
    json.dump(out, open(os.path.join(HERE, "f22_multistep_lightcone.json"), "w"), indent=1)
