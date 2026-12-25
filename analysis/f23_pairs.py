"""F23: pair correlations of the public 805-qubit genomic and 484-qubit D-Wave models.
Circuit: exact (Lemma 1, |S|<=2). Sampler: empirical, from drawn bit strings. Data: held-out split of the original work."""
import os, sys, json, time, numpy as np
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); OUT = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, OUT)
from iqp_io import load, CFG
from meanfield import split_params, sample_meanfield
NS = 100_000
def exact_pairs(t1, T):
    n = len(t1); c = np.cos(2 * T)  # single: mu_i = cos(2 th_i) prod_{l != i} cos(2 T_il)
    mu1 = np.cos(2 * t1) * np.prod(c, axis=1); Q = np.eye(n); C = np.eye(n)
    for i in range(n):
        P = np.cos(2 * (T[i] + T)); M = np.cos(2 * (T[i] - T))            # rows j, columns l
        P[:, i] = 1; M[:, i] = 1; idx = np.arange(n); P[idx, idx] = 1; M[idx, idx] = 1
        q = 0.5 * (np.cos(2 * (t1[i] + t1)) * P.prod(1) + np.cos(2 * (t1[i] - t1)) * M.prod(1))
        q[i] = 1; Q[i] = q; C[i] = q * np.cos(2 * T[i]) ** 2; C[i, i] = 1
    return mu1, Q, C
def corr(mu1, M2):
    s = np.sqrt(np.maximum(1 - mu1 ** 2, 1e-12)); R = (M2 - np.outer(mu1, mu1)) / np.outer(s, s); np.fill_diagonal(R, 1); return R
res = {}
for ds, f in [("genomic-805", "genomic"), ("dwave", "dwave")]:
    n, _ = CFG[ds]; t1, T = split_params(load(f"IqpSimulator_{ds}"), n)
    mu1, Q, C = exact_pairs(t1, T); assert np.allclose(Q, Q.T, atol=1e-10)
    t = time.time(); X = sample_meanfield(t1, T, NS, rng=0); dt = time.time() - t
    P = 1. - 2 * X; m1 = P.mean(0); M2 = np.zeros((n, n))
    with np.errstate(all="ignore"):
        for s in range(0, NS, 10000): M2 += P[s:s + 10000].T @ P[s:s + 10000]
    M2 /= NS; assert np.abs(M2 - C)[np.triu_indices(n, 1)].max() < 6 / np.sqrt(NS), "samples disagree with exact sampler moments"
    D = np.loadtxt(f"{ROOT}/data/{f}/test.csv", delimiter=",")
    vals = np.unique(D); assert D.shape[1] == n and len(vals) == 2, (D.shape, vals)
    S = 1. - 2 * (D == vals[1]); 
    with np.errstate(all="ignore"): d1, D2 = S.mean(0), S.T @ S / len(S)
    iu = np.triu_indices(n, 1); RQ, RS, RD, RC = corr(mu1, Q), corr(m1, M2), corr(d1, D2), corr(mu1, C)
    r = dict(n=n, sec_for_samples=dt, n_samples=NS, n_test=len(S), pearson_samples_vs_circuit=np.corrcoef(RS[iu], RQ[iu])[0, 1], maxabs_exact=np.abs(RC - RQ)[iu].max(),
             rms_samples_vs_circuit=np.sqrt(np.mean((RS - RQ)[iu] ** 2)), rms_exact_sampler_vs_circuit=np.sqrt(np.mean((RC - RQ)[iu] ** 2)),
             rms_circuit_vs_data=np.sqrt(np.mean((RQ - RD)[iu] ** 2)), pearson_circuit_vs_data=np.corrcoef(RQ[iu], RD[iu])[0, 1], single_max=np.abs(mu1 - d1).max())
    res[ds] = {k: float(v) for k, v in r.items()}; print(ds, json.dumps(res[ds], indent=1))
    np.savez_compressed(OUT + f"f23_pairs_{f}.npz", RQ=RQ.astype("f4"), RS=RS.astype("f4"), RD=RD.astype("f4"), RC=RC.astype("f4"))
json.dump(res, open(OUT + "f23_pairs.json", "w"), indent=1)
