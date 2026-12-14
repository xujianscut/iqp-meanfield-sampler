"""Figures for the PRL draft. Inputs: analysis/f10_mf_mmd.json, f11_bound.json, f12_small_tvd.json, f13_orders.json, f14_ensemble.json."""
import os
ROOT = os.environ.get("IQP_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
A = ROOT + "/analysis/"; O = ROOT + "/paper/figs/"
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]; GR = "#666666"; MK = ["o", "s", "^", "D"]
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "font.family": "serif"})
f10 = json.load(open(A + "f10_mf_mmd.json")); f11 = json.load(open(A + "f11_bound.json")); f12 = json.load(open(A + "f12_small_tvd.json")); f13 = json.load(open(A + "f13_orders.json")); f14 = json.load(open(A + "f14_ensemble.json"))
assert len(f10) == 4 and len(f11["synthetic"]) == 72 and len(f12) == 10 and len(f13) == 4 and len(f14) == 24
NICE = {"genomic-805": "genomic", "dwave": "D-Wave", "MNIST": "MNIST", "scale_free": "scale-free"}

# ---------- Fig 1: MMD^2 vs n, simulation vs exact ensemble average (Proposition 1, f14) ----------
fig, ax = plt.subplots(figsize=(3.4, 3.0))
for ci, (c, m) in enumerate([(0.5, 4), (0.5, 10), (0.8, 4), (0.8, 10)]):
    rows = [r for r in f11["synthetic"] if r["c"] == c and r["m"] == m]; ns = sorted({r["n"] for r in rows}); assert len(ns) == 6
    mu = np.array([np.mean([r["MMD2"] for r in rows if r["n"] == n]) for n in ns]); se = np.array([np.std([r["MMD2"] for r in rows if r["n"] == n], ddof=1) / np.sqrt(3) for n in ns])
    th = [r for r in f14 if r["c"] == c and r["m"] == m]; assert [r["n"] for r in th] == ns
    ax.plot(ns, [r["ensemble"] for r in th], color=C[ci], lw=1.0, zorder=1)
    ax.errorbar(ns, mu, yerr=se, color=C[ci], marker=MK[ci], ms=4, capsize=0, ls="none", label=f"random, $c={c}$, $m={m}$")
ax.plot([], [], color=GR, lw=1.0, label="exact average (Prop. 1)")
for ds, v in f10.items():
    n = {"genomic-805": 805, "dwave": 484, "MNIST": 784, "scale_free": 1000}[ds]
    ax.plot(n, v["MMD2_meanfield_avg"], marker="*", ms=9, color="#191919", ls="none", zorder=5)
    off = {"MNIST": (-30, 4), "scale_free": (5, -2), "genomic-805": (5, -6), "dwave": (5, 2)}[ds]
    ax.annotate(NICE[ds], (n, v["MMD2_meanfield_avg"]), xytext=off, textcoords="offset points", fontsize=7)
ax.plot([], [], marker="*", ms=8, color="#191919", ls="none", label="trained public models")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("number of qubits $n$"); ax.set_ylabel(r"MMD$^2$(IQP, mean-field sampler)")
ax.set_xlim(80, 6000); ax.legend(fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2); fig.tight_layout(); fig.savefig(O + "fig1_scaling.pdf"); fig.savefig(O + "fig1_scaling.png", dpi=300)

# ---------- Fig 2: per-order agreement (a) and fit to held-out data (b) ----------
fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.7))
ks = [1, 2, 3, 4, 6, 8, 10]
for i, ds in enumerate(["genomic-805", "dwave", "MNIST", "scale_free"]):
    axs[0].plot(ks[1:], [100 * f13[ds][f"random_k{k}"]["relvec_C_vs_Q"] for k in ks[1:]], color=C[i], marker=MK[i], ms=3.5, label=NICE[ds])
axs[0].set_xlabel("moment order $k$"); axs[0].set_ylabel(r"$\|\mu_C-\mu_Q\|/\|\mu_Q\|$ (%)"); axs[0].legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2); axs[0].set_title("(a)", fontsize=8, loc="left")
for i, (ds, fam) in enumerate([("genomic-805", "contig"), ("dwave", "random")]):
    kk = [k for k in ks if f13[ds][f"{fam}_k{k}"].get("relerr_Q_test") is not None]
    axs[1].plot(kk, [f13[ds][f"{fam}_k{k}"]["relerr_Q_test"] for k in kk], color=C[i], marker=MK[i], ms=3.5, label=f"{NICE[ds]}: IQP")
    axs[1].plot(kk, [f13[ds][f"{fam}_k{k}"]["relerr_C_test"] for k in kk], color=C[i], ls=":", marker=MK[i], mfc="white", ms=3.5, label=f"{NICE[ds]}: mean-field")
axs[1].set_xlabel("moment order $k$"); axs[1].set_ylabel("rel. error vs held-out"); axs[1].legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=1); axs[1].set_title("(b)", fontsize=8, loc="left")
fig.tight_layout(); fig.savefig(O + "fig2_orders.pdf"); fig.savefig(O + "fig2_orders.png", dpi=300)

# ---------- Fig 3: small-n exact comparison ----------
fig, ax = plt.subplots(figsize=(3.4, 1.9)); tv = []
for j, n in enumerate([12, 16]):
    D = sorted([v for v in f12.values() if v["n"] == n], key=lambda d: d["NLL_test_Q"])
    g1 = [d["NLL_test_Q"] - d["NLL_test_C"] for d in D]; g2 = [d["NLL_test_Q"] - d["NLL_test_maxent2_data"] for d in D]
    x = j + np.linspace(-0.12, 0.12, len(D))
    ax.plot(x - 0.18, g1, ls="none", marker="o", color=C[0], ms=4, label="mean-field sampler (no training)" if j == 0 else None)
    ax.plot(x + 0.18, g2, ls="none", marker="s", color=C[1], ms=4, label="pairwise max-ent fit to data" if j == 0 else None)
    tv.append(np.mean([d["TVD_QC"] for d in D]))
ax.axhline(0, color=GR, lw=0.6); ax.set_xticks([0, 1]); ax.set_xticklabels([f"$n=12$\nTVD(IQP,MF)={tv[0]:.2f}", f"$n=16$\nTVD(IQP,MF)={tv[1]:.2f}"], fontsize=7); ax.set_xlim(-0.6, 1.6)
ax.set_ylabel("test NLL gain over IQP (bits)"); ax.legend(fontsize=6, loc="upper left"); ax.set_ylim(-0.15, 0.75)
fig.tight_layout(); fig.savefig(O + "fig3_smalln.pdf"); fig.savefig(O + "fig3_smalln.png", dpi=300)
print("ok")
