"""Training-free mean-field sampler for one- and two-body IQP circuits.

Circuit: H^n exp(-i[sum_i th_i Z_i + sum_{i<j} th_ij Z_i Z_j]) H^n |0^n>  (iqpopt convention).
Sampler: z ~ Uniform{+-1}^n, h_i = th_i + sum_j th_ij z_j, x_i ~ Bernoulli(sin^2 h_i) independently.
Its parity moments differ from the circuit's by at most 4 sum_{i<j in S} th_ij^2 (Theorem 1)."""
import numpy as np


def split_params(theta, n):
    """Flat iqpopt parameter vector (weight-1 gates, then pairs in itertools.combinations order) -> (th_i, symmetric th_ij)."""
    theta = np.asarray(theta, float); iu = np.triu_indices(n, 1)
    assert theta.shape == (n + len(iu[0]),), "expected n single-qubit and n(n-1)/2 pair parameters"
    T = np.zeros((n, n)); T[iu] = theta[n:]
    return theta[:n].copy(), T + T.T


def sample_meanfield(theta1, T, nsamples, rng=None, batch=4096):
    """Draw `nsamples` bit strings (uint8 array, shape (nsamples, n)). Cost O(n^2) per sample."""
    rng = np.random.default_rng(rng); theta1 = np.asarray(theta1, float); T = np.asarray(T, float); n = len(theta1)
    assert T.shape == (n, n) and np.allclose(T, T.T) and np.allclose(np.diag(T), 0), "T must be symmetric with zero diagonal"
    out = np.empty((nsamples, n), np.uint8)
    for s in range(0, nsamples, batch):
        b = min(batch, nsamples - s)
        z = rng.choice(np.array([-1., 1.]), size=(b, n))
        with np.errstate(all="ignore"):   # silences spurious matmul warnings of numpy 2.0 + Accelerate on macOS
            h = theta1 + z @ T
        assert np.all(np.isfinite(h))
        out[s:s + b] = rng.random((b, n)) < np.sin(h) ** 2
    return out


def moment_meanfield(S, theta1, T):
    """Exact parity moment E(-1)^{sum_{i in S} x_i} of the sampler, Eq. (4); cost O(2^|S| |S| n)."""
    S = np.asarray(S, int); k = len(S); out = np.ones(len(theta1), bool); out[S] = False
    Z = 1 - 2 * ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1)
    A = np.cos(2 * Z @ theta1[S]) * np.prod(np.cos(2 * Z @ T[np.ix_(S, out)]), axis=1)
    return float(np.mean(A * np.prod(np.cos(2 * Z @ T[np.ix_(S, S)]), axis=1)))


if __name__ == "__main__":  # self-test: sample moments match the exact formula
    rng = np.random.default_rng(0); n = 12
    t1 = rng.uniform(-np.pi, np.pi, n); G = np.triu(rng.normal(0, 0.5 / np.sqrt(n), (n, n)), 1); T = G + G.T
    X = sample_meanfield(t1, T, 400000, rng=1); par = 1 - 2 * X.astype(float)
    for S in [[0], [1, 5], [2, 3, 7], [0, 4, 8, 11]]:
        emp = float(np.mean(np.prod(par[:, S], axis=1))); ex = moment_meanfield(S, t1, T)
        assert abs(emp - ex) < 5 / np.sqrt(len(X)), (S, emp, ex)
        print(S, f"sample {emp:+.4f}  exact {ex:+.4f}")
    print("ok")
