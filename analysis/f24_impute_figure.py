"""F24: per-context conditional probabilities and per-individual accuracies for the imputation figure."""
import os, sys, json, numpy as np
OUT = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, OUT)
from f20_downstream import load, joint_tables, read_data, contexts
n = 805; th = 2 * load("IqpSimulator_genomic-805"); P = np.zeros((n, n)); P[np.triu_indices(n, 1)] = th[n:]
pr = joint_tables(th[:n], P + P.T); rate = pr[:, :, 1, :] / pr.sum(2); w = pr.sum(2)[:, :, 0]
tr, te, donor = read_data(); ix = np.arange(n - 4); ctr, ytr = contexts(tr); c, y = contexts(te)
cnt = np.zeros((n - 4, 16, 2)); np.add.at(cnt, (ix, ctr, ytr), 1); loc = (cnt[:, :, 1] + 1) / (cnt.sum(2) + 2)
site = np.broadcast_to((ytr.sum(0) + 1) / (len(ytr) + 2), y.shape); out = {}
for k, p in dict(circuit=rate[ix, c, 0], sampler=rate[ix, c, 1], local=loc[ix, c], site=site).items():
    a = np.bincount(donor, weights=((p >= .5) == y).mean(1)) / 2; l = np.bincount(donor, weights=-np.log2(np.where(y, p, 1 - p)).mean(1)) / 2
    out[k] = dict(acc=a.mean(), acc_ci=1.96 * a.std(ddof=1) / np.sqrt(len(a)), nll=l.mean(), nll_ci=1.96 * l.std(ddof=1) / np.sqrt(len(l)), n=len(a))
d = np.abs(rate[..., 0] - rate[..., 1]); flips = int(((rate[..., 0] >= .5) != (rate[..., 1] >= .5)).sum())
out["ctx"] = dict(n=int(d.size), flips=flips, max=float(d.max()), mean=float(d.mean()), weighted_mean=float((d * w).sum() / w.sum()))
assert flips == 7 and d.size == 12816
np.savez(OUT + "f24_impute.npz", rate=rate, w=w); json.dump(out, open(OUT + "f24_impute.json", "w"), indent=1, default=float); print(json.dumps(out, default=float, indent=1))
