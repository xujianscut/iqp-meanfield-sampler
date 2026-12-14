"""F5b on real data: contiguous windows of n SNPs (genomic-805, our train/test split). Truth unknown -> held-out NLL,
TVD/MMD to held-out empirical distribution."""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys, json, time, numpy as np, pandas as pd, jax, jax.numpy as jnp
sys.path.insert(0, ROOT + "/analysis")
from f5lib import Exact, tvd, kl, H, fit_maxent2
import iqpopt as iqp, iqpopt.gen_qml as gen
from iqpopt.utils import local_gates, initialize_from_data
from iqpopt.gen_qml.utils import sigma_heuristic
n = int(sys.argv[1]); seed = int(sys.argv[2]); W = int(sys.argv[3]) if len(sys.argv) > 3 else 2; LR = float(sys.argv[4]) if len(sys.argv) > 4 else 0.001; IT = int(sys.argv[5]) if len(sys.argv) > 5 else 3000; SS = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0; tag = "" if len(sys.argv) <= 3 else f"_w{W}_lr{LR}_it{IT}" + ("" if SS == 1.0 else f"_ss{SS}"); rng = np.random.default_rng(100 + seed)
import os; SPL = os.environ.get("SPLIT", ""); suf = "_ind" if SPL == "ind" else ""
Xtr_all = pd.read_csv(fROOT + "/data/genomic/train{suf}.csv", header=None).to_numpy(int)
Xte_all = pd.read_csv(fROOT + "/data/genomic/test{suf}.csv", header=None).to_numpy(int)
off = int(rng.integers(0, 805 - n)); Xtr, Xte = Xtr_all[:, off:off + n], Xte_all[:, off:off + n]
E = Exact(n); p_te = E.empirical(Xte); p_tr = E.empirical(Xtr)
gl = local_gates(n, W); circ = iqp.IqpSimulator(n_qubits=n, gates=gl, sparse=False); sig = [float(x) * SS for x in sigma_heuristic(Xtr, 3)]
p0 = initialize_from_data(gl, jnp.array(Xtr), scale=0.001, param_noise=0.)
tr = iqp.Trainer("Adam", gen.mmd_loss_iqp, stepsize=LR)
tr.train(IT, {"params": p0, "iqp_circuit": circ, "ground_truth": jnp.array(Xtr), "sigma": sig, "n_ops": 1000, "n_samples": 1000},
         convergence_interval=500, random_state=seed)
th = np.asarray(tr.final_params); np.save(fROOT + "/analysis/f5b/params_genomic_n{n}_s{seed}{tag}{suf}.npy", th); p_iqp = E.iqp_probs(th, [tuple(g[0]) for g in gl])
LIGHT = os.environ.get("LIGHT", "") == "1"   # train and evaluate the IQP only (used for the KL scaling study, f16)
models = {"IQP_trained": p_iqp} if LIGHT else {"IQP_trained": p_iqp, "spoof32_IQPmoments": E.fit_mixture(p_iqp, 32, sig, seed=seed), "maxent2_IQPmoments": fit_maxent2(E, p_iqp),
          "spoof32_datamoments": E.fit_mixture(p_tr, 32, sig, seed=seed), "maxent2_datamoments": fit_maxent2(E, p_tr)}
idx = E.idx(Xte)
r = {"n": n, "seed": seed, "offset": off, "H_train_emp": H(p_tr), "H_iqp": H(p_iqp), "theta_pair_rms": float(np.sqrt(np.mean(th[n:] ** 2))), "W": W, "LR": LR, "IT": IT, "SS": SS, "sig": sig, "final_loss": float(np.asarray(tr.losses)[-1]) if hasattr(tr, "losses") else None}
for k, q in models.items():
    r[k] = {"MMD_to_IQP": E.mmd2(q, p_iqp, sig), "MMD_to_test": E.mmd2(q, p_te, sig), "TVD_to_IQP": tvd(q, p_iqp), "TVD_to_test": tvd(q, p_te),
            "test_NLL_bits": float(-np.mean(np.log2(np.maximum(q[idx], 1e-300))))}
print(json.dumps(r), flush=True)
json.dump(r, open(fROOT + "/analysis/f5b/genomic_n{n}_s{seed}{tag}{suf}.json", "w"), indent=1)
