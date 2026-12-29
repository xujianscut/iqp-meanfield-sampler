# Training-free classical sampling of trained IQP Born machines

Code for "Trained IQP Born machines are classically sampleable at their training precision"
(J. Xu, C. Li, D. Zeng, Q. Zhao), [arXiv:2612.25784](https://arxiv.org/abs/2612.25784).

For a one- and two-body IQP circuit `H^n exp(-i[sum_i th_i Z_i + sum_{i<j} th_ij Z_i Z_j]) H^n |0>`, the mean-field sampler draws
`z ~ Uniform{+-1}^n`, sets `h_i = th_i + sum_j th_ij z_j`, and samples each bit independently with `P(x_i = 1) = sin^2(h_i)`.
Its parity moments differ from the circuit's by at most `4 sum_{i<j in S} th_ij^2`. For couplings bounded by `kappa / sqrt(n)`, its worst-case total variation error on `k` qubits
vanishes if and only if `k = o(sqrt n)` (Theorem 5).
The same construction applies to diagonal gates of any order, with `h_i = sum_{g contains i} th_g prod_{j in g, j != i} z_j`.

## Usage
```python
from analysis.iqp_io import load, CFG          # public trained parameters (see Setup)
from analysis.meanfield import split_params, sample_meanfield
n, _ = CFG["genomic-805"]
th1, T = split_params(load("IqpSimulator_genomic-805"), n)
X = sample_meanfield(th1, T, 10000, rng=0)      # (10000, 805) uint8 samples, no training, no quantum hardware
```
`python analysis/meanfield.py` runs a self-test against the exact sampler moments.

## Layout
| file | content |
|---|---|
| `analysis/meanfield.py` | the sampler (`sample_meanfield`), parameter unpacking, exact sampler moments |
| `analysis/iqp_io.py` | loader for the public trained parameters (restricted unpickler, no jax needed) |
| `analysis/f9_mf.py` | brute-force check (n = 10) of the exact moment identity, the sampler moments, and the moment bound |
| `analysis/f10_mf_mmd.py` | MMD^2 between the four public models and the sampler: exact moments for subsets of size <= 14, otherwise Monte Carlo with variance-corrected squares |
| `analysis/f10b_sigma_grid.py` | same on the bandwidth grid sigma = 4..15 (genomic, MNIST) |
| `analysis/f11_bound.py` | bounds on public models and n-scaling on random dense couplings (Fig. 2a) |
| `analysis/f14_ensemble.py` | exact ensemble average of MMD^2 for random dense couplings (Proposition 1, lines in Fig. 2a) |
| `analysis/f15_pair_lower.py` | exact pair-moment lower bound on MMD^2 for the public models (Corollary 2) |
| `analysis/f18_local_tv.py` | total variation between circuit and sampler on random 4- and 6-qubit marginals of the public models, with the bound of Theorem 3 |
| `analysis/f22_multistep_lightcone.py` | exact check of the light-cone bound for multi-step conditional generation (Corollary 6): two-step 4 + 5 bit and three-step 18-bit generators, numpy only |
| `analysis/f16_kl.py` | KL divergence D(p_Q‖p_C) versus n (8 to 20 SNP windows and random circuits) and test metrics of classical models (its maximum-entropy fit and single-probability MMD are superseded by `f28_training_kernel.py` in the article) (`python analysis/f16_kl.py trained` / `synthetic`); 8- and 20-SNP windows trained with `analysis/f5b/run_light.sh <n>` |
| `analysis/f17_gpu.py`, `f17_eval.py`, `f17_mixture.py` | re-implemented trained Bernoulli-mixture spoofer (hyperparameters of arXiv:2612.00529, Table I): GPU fit and timing (`python f17_gpu.py <dataset> <params.npy>`, params from `iqp_io.load`), MMD^2 on the same subset draws as the sampler (`f17_eval.py`), CPU-only version (`f17_mixture.py`) |
| `analysis/f19_orders_objective.py` | circuit vs pairwise Ising model trained on the same exact kernel objective, bandwidths scaled by 1, 0.5, 0.3, 0.15 (`python analysis/f19_orders_objective.py <n> <window seed>`; results for n = 12 and 16 in `analysis/f19/`; n = 16 needs about 4 GB of memory per process) |
| `analysis/f20_downstream.py`, `f20_certificate.py`, `f20_verify.py` | SNP imputation from two neighbors on each side with the public genomic model: held-out accuracy and log loss of circuit and sampler, worst case over all 2^805 strings by dynamic programming, independent re-evaluation |
| `analysis/f21_pairwise_residual.py` | test log-likelihood of (1-t)B + t p_Q, with B the pairwise maximum-entropy projection of the circuit |
| `analysis/f13_orders.py` | per-order agreement and errors against held-out data (Fig. 4c,d) |
| `analysis/make_split_ind.py`, `f5b_genomic.py`, `f12_small_tvd.py` | individual-level split, training of small IQP models, exact full-distribution comparison (Fig. 6) |
| `analysis/f23_pairs.py` | pair correlations of held-out data, circuit (exact) and 10^5 sampler strings for the genomic and D-Wave models (Fig. 4a) |
| `analysis/f24_impute_figure.py` | per-context probabilities and per-individual scores of the imputation task (Fig. 5) |
| `analysis/f25_hidden_exact.py` | state-vector check that the visible marginal is reproduced exactly without visible-visible couplings (Corollary 3) |
| `analysis/f26_order_bounds.py` | exact check of the moment and total-variation bounds for diagonal gates of arbitrary order (Theorems 1 and 4), 38,100 cases with n = 7 |
| `analysis/f27_order_scaling.py` | total variation on four qubits against n for dense random circuits with all gates up to order 2, 3 and 4 (Fig. 3; runs for several minutes) |
| `analysis/f28_training_kernel.py` | MMD^2 rows of the small-n table in the training kernel (mean over the three bandwidths) and the pairwise maximum-entropy model fitted by Newton's method (`f28_training_kernel.py <n>` for n = 8, 12, 16, 20, then `merge`) |
| `analysis/f29_pair_tv.py` | total variation distance on every pair of qubits of the public models, row norms, bound of Corollary 1 |
| `analysis/f30_stratified_mmd.py` | second estimate of MMD^2 for the public models, with pairs summed exactly |
| `analysis/f31_threshold.py` | exact numbers for the sqrt(n) threshold (Theorem 5) and the closed form for disjoint pairs (Proposition 2) |
| `analysis/f32_heldout_mmd.py` | squared MMD between circuit and held-out data for the genomic and D-Wave models (needs `iqpopt`) |
| `analysis/make_tables.py` | LaTeX rows of the per-bandwidth and small-n tables |
| `paper/figs/make_fig_order.py` | Fig. 3 and the fitted exponents |
| `paper/figs/make_figs_letter.py` | figures of the earlier letter version |
| `paper/figs/make_figs.py` | figures from the JSON results in `analysis/` |

Result JSONs and the trained small-model parameters (`analysis/f5b/`) are included, so `make_figs.py` runs without recomputation.

## Setup
Python 3.11 with `pennylane==0.39`, `jax==jaxlib==0.4.35`, `autoray<0.7`, `optax`, `numpy`, `mpmath`, `pandas`, `scikit-learn`, `matplotlib`, and
[`iqpopt`](https://github.com/XanaduAI/iqpopt) (only needed for `f5b_genomic.py` and `f32_heldout_mmd.py`).

```
export IQP_ROOT=$PWD                      # default: repository root
git clone https://github.com/XanaduAI/scaling-gqml repos/scaling-gqml   # trained parameters
```
Data: the 805-SNP haplotypes (`real805.hapt`, from the download script in `scaling-gqml/paper/datasets/genomic`) go to `data/genomic/`;
the haplotype-level split used by the original work is `data/genomic/train.csv,test.csv`, the individual-level split is made by
`make_split_ind.py`. D-Wave data: Zenodo record referenced in `scaling-gqml/paper/datasets/dwave`, files `data/dwave/train.csv,test.csv`.
