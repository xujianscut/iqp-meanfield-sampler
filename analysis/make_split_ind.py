"""Individual-level train/test split of the 805-SNP 1000 Genomes haplotypes (two haplotypes per individual,
rows '<label> <ID>_A|_B ...'). One third of the 2504 individuals go to test (seed 666), so no individual is in both."""
import os, numpy as np
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data/genomic")
L = [l.split() for l in open(os.path.join(D, "real805.hapt"))]
ids = [l[1].rsplit("_", 1)[0] for l in L]; X = np.array([[int(v) for v in l[2:]] for l in L]); assert X.shape == (5008, 805)
u = sorted(set(ids)); assert len(u) == 2504
te = set(np.random.default_rng(666).choice(u, len(u) // 3, replace=False)); m = np.array([i in te for i in ids])
np.savetxt(os.path.join(D, "train_ind.csv"), X[~m], fmt="%d", delimiter=","); np.savetxt(os.path.join(D, "test_ind.csv"), X[m], fmt="%d", delimiter=",")
print("train", (~m).sum(), "test", m.sum())
