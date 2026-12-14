"""Load the public trained IQP parameters released with Recio-Armengol, Ahmed and Bowles (arXiv:2503.02934),
repository XanaduAI/scaling-gqml, cloned to $IQP_ROOT/repos/scaling-gqml. Pickles contain only jax arrays;
a restricted unpickler reconstructs them as numpy arrays without importing jax."""
import os, pickle, itertools, numpy as np
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PARAMS = os.path.join(ROOT, "repos/scaling-gqml/paper/training/trained_parameters")
# (n_qubits, max_gate_weight) from paper/training/best_hyperparameters.yaml (IqpSimulator section)
CFG = {"8_blobs": (16, 6), "2D_ising": (16, 4), "dwave": (484, 2), "scale_free": (1000, 2), "MNIST": (784, 2), "genomic-805": (805, 2)}
def _recon(fun, args, arr_state, aval_state=None):
    a = fun(*args); a.__setstate__(arr_state); return np.asarray(a)
class SafeU(pickle.Unpickler):
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}
    def find_class(self, mod, name):
        if (mod, name) == ("jax._src.array", "_reconstruct_array"): return _recon
        if (mod, name) in self.OK:
            import numpy.core.multiarray as m1
            return {"_reconstruct": m1._reconstruct, "ndarray": np.ndarray, "dtype": np.dtype}[name]
        raise pickle.UnpicklingError(f"blocked {mod}.{name}")
def load(name):
    with open(os.path.join(PARAMS, f"params_{name}.pkl"), "rb") as f: return np.asarray(SafeU(f).load(), dtype=float).ravel()
def gates(n, w):
    """iqpopt local_gates order: all weight-1 gates, then pairs in itertools.combinations order, etc."""
    return [g for k in range(1, w + 1) for g in itertools.combinations(range(n), k)]
