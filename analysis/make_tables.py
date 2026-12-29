"""Tables (per-bandwidth discrepancies, full distributions at small n), printed as LaTeX from the stored JSON results."""
import json, os, numpy as np
A = os.path.dirname(os.path.abspath(__file__)) + "/"; J = lambda f: json.load(open(f))
def sci(x, d=1): m, e = f"{x:.{d}e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$"
f10 = J(A + "f10_mf_mmd.json"); f15 = J(A + "f15_pair_lower.json"); N = [("dwave", "D-Wave"), ("MNIST", "MNIST"), ("genomic-805", "Genomic"), ("scale_free", "Scale-free")]; rows = []
for d, t in N:
    S = sorted([(k, v) for k, v in f10[d].items() if k.startswith("sigma")], key=lambda x: -float(x[0][5:])); assert len(S) == 3; L = sorted(f15[d]["per_sigma"], key=lambda r: -r["sigma"])
    for i, ((k, v), l) in enumerate(zip(S, L)):
        assert abs(float(k[5:]) - l["sigma"]) < .01 and abs(l["MMD2"] / v["MMD2_meanfield"] - 1) < 1e-3
        rows.append(f"{t if i == 0 else ''} & {float(k[5:]):.2f} & {v['mean_k']:.1f} & {sci(v['MMD2_meanfield'])} $\\pm$ {sci(v['se'])} & {sci(l['lower'])} & {sci(v['MMD2_product'])}" + r" \\")
print("\n".join(rows)); print()
R = J(A + "f16_kl_trained.json"); K = J(A + "f28_training_kernel.json"); ns = (8, 12, 16, 20); assert len(R) == 20 and set(R) == set(K)
for k, v in R.items():      # MMD^2 in the training kernel and the converged maximum-entropy fit
    r, d = K[k], v["vs_data"]; d["IQP"]["MMD2"] = r["Q"]; d["maxent2_data"].update(MMD2=r["M"], NLL_test=r["M_nll"], TVD_test=r["M_tv"])
    if "C" in r: d["meanfield"]["MMD2"] = r["C"]; v["MMD2_QC"] = r["QC"]
R = list(R.values())
def cell(f):
    o = []
    for n in ns:
        x = [f(v) for v in R if v["n"] == n]; assert len(x) == 5
        o.append(None if any(y is None for y in x) else (np.mean(x), np.std(x, ddof=1) / 5 ** .5))
    return o
g = lambda *k: lambda v: (lambda d: d)(__import__("functools").reduce(lambda a, b: a.get(b) if isinstance(a, dict) else None, k, v))
diff = lambda b, m: lambda v: None if m not in v["vs_data"].get(b, {}) else v["vs_data"]["IQP"][m] - v["vs_data"][b][m]
def line(name, f, d, s=1): print(name + " & " + " & ".join("n/a" if c is None else f"${s*c[0]:.{d}f}\\pm{s*c[1]:.{d}f}$" for c in cell(f)) + r" \\")
line(r"$D(\pq\|\pc)$ (bits)", g("KL_QC"), 2); line(r"$D(\pc\|\pq)$ (bits)", g("KL_CQ"), 2); line(r"$\TV(\pq,\pc)$", g("TVD"), 3); line(r"$10^4\,\MMD^2(\pq,\pc)$", g("MMD2_QC"), 1, 1e4)
for m, t, d, s in [("NLL_test", "log loss (bits)", 2, 1), ("TVD_test", "total variation", 3, 1), ("MMD2", r"$10^4\,\MMD^2$", 1, 1e4)]:
    line(f"Circuit, {t}", g("vs_data", "IQP", m), d, s); line(f"Sampler, {t}", g("vs_data", "meanfield", m), d, s); line(f"Pairwise maximum entropy, {t}", g("vs_data", "maxent2_data", m), d, s)
