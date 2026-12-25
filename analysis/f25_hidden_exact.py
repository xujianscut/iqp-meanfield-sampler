"""F25: exact check that the visible marginal of a two-body IQP circuit without visible-visible couplings equals that of the sampler
(arbitrary fields, visible-hidden and hidden-hidden couplings of order one). Control: with visible-visible couplings the two differ."""
import json, numpy as np
def signs(n): return 1. - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
def circuit(t, T, nv):
    n = len(t); Z = signs(n); a = np.exp(-1j * (Z @ t + .5 * np.einsum("bi,ij,bj->b", Z, T, Z))) / 2 ** (n / 2); a = a.reshape([2] * n)
    for ax in range(n): a = np.stack([a.take(0, ax) + a.take(1, ax), a.take(0, ax) - a.take(1, ax)], ax) / 2 ** .5
    return (np.abs(a.reshape(-1)) ** 2).reshape(2 ** (n - nv), 2 ** nv).sum(0)      # bit i of the index = qubit i, visible qubits are 0..nv-1
def sampler(t, T, nv):
    n = len(t); s = np.sin(t + signs(n) @ T)[:, :nv] ** 2; X = (np.arange(2 ** nv)[:, None] >> np.arange(nv)) & 1
    return np.array([np.prod(np.where(x, s, 1 - s), axis=1).mean() for x in X])
rng = np.random.default_rng(0); r = {"no_vv": [], "with_vv": []}
for nv, nh in [(2, 3), (3, 4), (4, 4), (5, 5), (4, 6)]:
    for _ in range(20):
        n = nv + nh; t = rng.uniform(-np.pi, np.pi, n); G = np.triu(rng.uniform(-np.pi, np.pi, (n, n)), 1); T = G + G.T; r["with_vv"].append(.5 * np.abs(circuit(t, T, nv) - sampler(t, T, nv)).sum())
        T[:nv, :nv] = 0; p = circuit(t, T, nv); assert abs(p.sum() - 1) < 1e-12; r["no_vv"].append(.5 * np.abs(p - sampler(t, T, nv)).sum())
out = dict(cases=len(r["no_vv"]), max_TV_no_vv=max(r["no_vv"]), median_TV_with_vv=float(np.median(r["with_vv"])), min_TV_with_vv=min(r["with_vv"])); assert out["max_TV_no_vv"] < 1e-12
json.dump(out, open(__file__.replace(".py", ".json"), "w"), indent=1); print(out)
