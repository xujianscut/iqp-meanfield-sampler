"""F32: squared MMD between two public trained circuits and their public test splits, averaged over the three training bandwidths, with the
bias-corrected estimator of iqpopt (five seeds, 1,000 operators and 1,000 sign samples per bandwidth). Needs iqpopt, data/genomic/test.csv and data/dwave/test.csv."""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, HERE); ROOT = os.environ.get("IQP_ROOT", os.path.dirname(HERE[:-1]))
import pandas as pd, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import iqpopt as iqp, iqpopt.gen_qml as gen
from iqp_io import load, CFG, gates
from f10_mf_mmd import SIG
out = {}
for ds, d in (("genomic-805", "genomic"), ("dwave", "dwave")):
    X = pd.read_csv(f"{ROOT}/data/{d}/test.csv", header=None).to_numpy(int); n = CFG[ds][0]; assert X.shape[1] == n and set(np.unique(X)) == {0, 1}
    c = iqp.IqpSimulator(n_qubits=n, gates=[[list(g)] for g in gates(n, 2)], sparse=False); th = jnp.array(load(f"IqpSimulator_{ds}"))
    v = [float(gen.mmd_loss_iqp(th, c, jnp.array(X), sigma=SIG[ds], n_ops=1000, n_samples=1000, key=jax.random.PRNGKey(1000 + r), max_batch_ops=500, max_batch_samples=500)) for r in range(5)]
    out[ds] = {"MMD2": float(np.mean(v)), "sd_over_seeds": float(np.std(v)), "test_strings": len(X)}; print(ds, out[ds], flush=True)
json.dump(out, open(HERE + "f32_heldout_mmd.json", "w"), indent=1)
