"""Figures 1-5 of the article. Sizes are final sizes (text width 5.15 in). usage: make_figs.py [1 2 3 4 5]"""
import json, os, sys, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Circle
from matplotlib.colors import LinearSegmentedColormap
O = os.path.dirname(os.path.abspath(__file__)) + "/"; A = N = os.path.abspath(O + "../../analysis") + "/"
W = 5.15; QC, SC, CL, GR, INK = "#257de0", "#f47230", "#00b894", "#666666", "#191919"
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "font.size": 7.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "legend.handletextpad": .4, "legend.borderaxespad": .2, "text.color": INK})
J = lambda p: json.load(open(p)); DS = ["dwave", "MNIST", "genomic-805", "scale_free"]
NICE = {"genomic-805": "Genomic", "dwave": "D-Wave", "MNIST": "MNIST", "scale_free": "Scale-free"}; NQ = {"dwave": 484, "MNIST": 784, "genomic-805": 805, "scale_free": 1000}
def tag(ax, s, x=-.02, y=1.0, dx=-24, dy=6): ax.annotate(s, (0, 1), xycoords="axes fraction", xytext=(dx, dy), textcoords="offset points", fontsize=9, fontweight="bold", va="bottom")
def save(f, name): f.savefig(O + name + ".pdf", dpi=450); plt.close(f); print(name)

def fig1():
    f = plt.figure(figsize=(W, 2.95)); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, 2.95); ax.axis("off")
    def box(x, y, w, h, t, c, fc, fs=7.5): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.06", fc=fc, ec=c, lw=1)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, linespacing=1.3)
    def arr(p, q, c=GR, **k): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=1.1, color=c, shrinkA=0, shrinkB=0, **k))
    ax.text(.03, 2.80, "a", fontsize=9, fontweight="bold")
    box(.12, 1.98, .72, .5, "Data", GR, "#f3f3f3"); arr((.84, 2.23), (1.08, 2.23))
    box(1.08, 1.98, 1.16, .5, "Classical training\n(kernel discrepancy)", GR, "#f3f3f3", 7); arr((2.24, 2.23), (2.48, 2.23))
    box(2.48, 1.98, .82, .5, "Trained angles\n" + r"$\theta_i,\ \theta_{ij}$", INK, "white", 7)
    arr((3.30, 2.32), (3.62, 2.55), QC); arr((3.30, 2.14), (3.62, 1.91), SC)
    box(3.62, 2.33, 1.42, .44, "Quantum processor\n" + r"samples $p_\mathrm{Q}$", QC, "#e9f2fc", 7); box(3.62, 1.69, 1.42, .44, "Classical sampler\n" + r"samples $p_\mathrm{C}$", SC, "#fef0e8", 7)
    ax.text(.03, 1.42, "b", fontsize=9, fontweight="bold"); ax.text(1.55, 1.42, "c", fontsize=9, fontweight="bold"); ax.text(3.42, 1.42, "d", fontsize=9, fontweight="bold")
    ax.text(.17, 1.425, "Circuit", fontsize=7.5); ax.text(1.69, 1.425, "Sampler", fontsize=7.5); ax.text(3.56, 1.425, "Origin of the error", fontsize=7.5)
    def qubit(x, y, c, fc="white", r=.095, t=None): ax.add_patch(Circle((x, y), r, fc=fc, ec=c, lw=1.1, zorder=5)); t and ax.text(x, y - .005, t, ha="center", va="center", fontsize=7, zorder=6)
    P = [(.30, 1.05), (1.12, 1.05), (.71, .36)]
    for i in range(3):
        for j in range(i): ax.plot(*zip(P[i], P[j]), color=QC, lw=1.4, zorder=1)
    for i, p in enumerate(P): qubit(*p, QC, t="$ijk$"[1 + i] if False else [r"$i$", r"$j$", r"$k$"][i])
    ax.text(.71, 1.12, r"$\theta_{ij}Z_iZ_j$", ha="center", fontsize=7, va="bottom"); ax.text(.71, .1, "coherent $ZZ$ phases", ha="center", fontsize=7, color=INK)
    for k, (yy, l) in enumerate([(1.13, "i"), (.80, "j"), (.47, "k")]):
        ax.text(1.72, yy, rf"$z_{l}=\pm1$", fontsize=7, va="center", ha="left"); qubit(3.12, yy, SC, t=rf"$x_{l}$", r=.115)
    for y1 in (1.13, .80, .47):
        for y2 in (1.13, .80, .47):
            if y1 != y2: ax.plot([2.14, 2.98], [y1, y2], color=SC, lw=.9, zorder=1)
    ax.text(2.45, .19, r"$h_i=\theta_i+\Sigma_j\,\theta_{ij}z_j$" + "\n" + r"$\Pr(x_i=1\,|\,z)=\sin^2h_i$", ha="center", va="center", fontsize=7, linespacing=1.35)
    ax.add_patch(Ellipse((4.02, .80), .72, .86, fc="#f3f3f3", ec=GR, lw=.8, ls=(0, (3, 2)), zorder=0)); ax.text(3.60, 1.17, "$S$", fontsize=8, ha="center")
    I = [(3.90, 1.05), (4.18, .80), (3.90, .55)]; E = [(4.86, 1.1), (4.9, .80), (4.86, .5)]
    for a in I:
        for b in E: ax.plot(*zip(a, b), color="#a9a9a9", lw=.7, zorder=1)
    for i in range(3):
        for j in range(i): ax.plot(*zip(I[i], I[j]), color="#ec4647", lw=1.8, zorder=2)
    for a in I: qubit(*a, INK, r=.075)
    for b in E: qubit(*b, GR, r=.075)
    ax.plot([3.50, 3.66], [.24, .24], color="#a9a9a9", lw=1); ax.text(3.72, .24, "reproduced exactly", fontsize=7, va="center")
    ax.plot([3.50, 3.66], [.09, .09], color="#ec4647", lw=1.8); ax.text(3.72, .09, r"error $\leq 4\,\Sigma\,\theta_{ij}^2$ inside $S$", fontsize=7, va="center")
    save(f, "fig1_overview")

def fig2():
    f10, f13 = J(A + "f10_mf_mmd.json"), J(A + "f13_orders.json"); z = np.load(N + "f23_pairs_genomic.npz"); r = J(N + "f23_pairs.json")["genomic-805"]
    from scipy.cluster.hierarchy import linkage, leaves_list, optimal_leaf_ordering
    from scipy.spatial.distance import pdist
    D = pdist(z["RD"], "correlation"); o = leaves_list(optimal_leaf_ordering(linkage(D, "average"), D)); assert sorted(o) == list(range(805))
    f = plt.figure(figsize=(W, 3.95)); cm = LinearSegmentedColormap.from_list("d", ["#0b4f9e", "#6aa9ea", "#f4f4f4", "#f08a8a", "#b01e2a"]); w = .268
    for i, (k, t) in enumerate([("RD", "Held-out data"), ("RQ", "Circuit (exact)"), ("RS", "Classical sampler")]):
        ax = f.add_axes([.065 + i * (w + .022), .59, w, w * W / 3.95]); M = z[k][np.ix_(o, o)].copy(); np.fill_diagonal(M, np.nan)
        im = ax.imshow(M, cmap=cm, vmin=-.5, vmax=.5, interpolation="antialiased", rasterized=True); ax.set_title(t, fontsize=8, pad=3); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(True)
        ax.set_xlabel("805 SNPs", labelpad=3)
        if i == 0: ax.set_ylabel("805 SNPs", labelpad=3); tag(ax, "a", dx=-19, dy=3)
    cb = f.colorbar(im, cax=f.add_axes([.93, .63, .013, .27]), ticks=[-.5, 0, .5]); cb.outline.set_linewidth(.5); cb.ax.set_title("$r$", fontsize=8, pad=4)
    b, h = .20, .26
    ax = f.add_axes([.10, b, .255, h]); tag(ax, "b", dx=-32); y = np.arange(4)
    assert len(f10) == 4
    ax.plot([f10[d]["MMD2_product_avg"] for d in DS], y, ls="none", marker="^", ms=5, color=CL, label="Product")
    H = J(A + "f32_heldout_mmd.json"); ax.plot([H["dwave"]["MMD2"], H["genomic-805"]["MMD2"]], [0, 2], ls="none", marker="D", ms=4, mfc="white", mec=QC, mew=1.1, label="Circuit to data")
    ax.plot([f10[d]["MMD2_meanfield_avg"] for d in DS], y, ls="none", marker="o", ms=5, color=SC, label="Sampler")
    ax.set_xscale("log"); ax.set_xlim(2e-8, .1); ax.set_xticks([1e-7, 1e-5, 1e-3, 1e-1]); ax.set_ylim(3.5, -.5); ax.set_yticks([]); ax.set_xlabel("MMD$^2$")
    for i, d in enumerate(DS): ax.axhline(i, color="#e4e4e4", lw=.6, zorder=0); ax.text(3.2e-8, i - .30 if d != "genomic-805" else i - .30, NICE[d], fontsize=7, va="center")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.36), ncol=1, fontsize=7, labelspacing=.15); 
    ax.spines["left"].set_visible(False)
    ks = [2, 3, 4, 6, 8, 10]; ax = f.add_axes([.435, b, .205, h]); tag(ax, "c", dx=-26); sh = {"dwave": ("s", INK), "genomic-805": ("o", "#6a4ce2"), "scale_free": ("D", "#ee7fac"), "MNIST": ("^", GR)}
    for d in ["dwave", "genomic-805", "scale_free", "MNIST"]: ax.plot(ks, [100 * f13[d][f"random_k{k}"]["relvec_C_vs_Q"] for k in ks], marker=sh[d][0], ms=3.5, lw=1.2, color=sh[d][1], label=NICE[d])
    ax.set_xlabel("Moment order $k$"); ax.set_ylabel("Deviation (%)"); ax.set_xticks([2, 4, 6, 8, 10]); ax.set_ylim(0, 8.6); ax.legend(loc="upper left", labelspacing=.15, handlelength=1.2, bbox_to_anchor=(0, 1.08))
    ax = f.add_axes([.755, b, .22, h]); tag(ax, "d", dx=-28); ks = [1] + ks
    for d, fam, ls in [("genomic-805", "contig", "-"), ("dwave", "random", "--")]:
        q = [f13[d][f"{fam}_k{k}"]["relerr_Q_test"] for k in ks]; c = [f13[d][f"{fam}_k{k}"]["relerr_C_test"] for k in ks]
        ax.plot(ks, q, color=QC, ls=ls, lw=1.2, marker="o" if ls == "-" else "s", ms=5.5, mfc="white", zorder=2); ax.plot(ks, c, color=SC, ls="none", marker="o" if ls == "-" else "s", ms=2.8, zorder=3)
        ax.text(5.0 if ls == "-" else 7.6, .76 if ls == "-" else .42, NICE[d], fontsize=7, ha="center", va="center")
    ax.plot([], [], color=QC, marker="o", mfc="white", ms=5.5, lw=1.2, label="Circuit"); ax.plot([], [], color=SC, marker="o", ls="none", ms=3, label="Sampler")
    ax.set_xlabel("Moment order $k$"); ax.set_ylabel("Error to held-out data"); ax.set_xticks([2, 4, 6, 8, 10]); ax.set_ylim(-.03, 1); ax.legend(loc="lower right", labelspacing=.15, handlelength=1.4, bbox_to_anchor=(1.06, -.04))
    save(f, "fig3_models")

def fig3():
    f10, f11, f14, f18 = J(A + "f10_mf_mmd.json"), J(A + "f11_bound.json")["synthetic"], J(A + "f14_ensemble.json"), J(A + "f18_local_tv.json"); assert len(f11) == 72 and len(f14) == 24
    f, (ax, bx) = plt.subplots(1, 2, figsize=(W, 2.45), gridspec_kw=dict(width_ratios=[1.25, 1])); f.subplots_adjust(left=.105, right=.985, bottom=.17, top=.9, wspace=.42)
    for (c, m), mk, col, dg in [((.5, 4), "o", "#3f2ba8", 1), ((.8, 4), "s", "#8f7bf0", 1.045), ((.5, 10), "^", "#257de0", .957)]:
        R = [r for r in f11 if r["c"] == c and r["m"] == m]; ns = sorted({r["n"] for r in R}); assert len(ns) == 6; G = [[r["MMD2"] for r in R if r["n"] == n] for n in ns]; assert all(len(g) == 3 for g in G)
        th = [r for r in f14 if r["c"] == c and r["m"] == m]; assert [r["n"] for r in th] == ns
        ax.plot(ns, [r["ensemble"] for r in th], color=col, lw=1, zorder=1); ax.errorbar(np.array(ns) * dg, [np.mean(g) for g in G], yerr=[np.std(g, ddof=1) / 3 ** .5 for g in G], color=col, marker=mk, ms=4, ls="none", lw=1, label=f"$c={c}$, $m={m}$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(80, 5500); ax.set_xticks([100, 300, 1000, 3000], ["100", "300", "1,000", "3,000"]); ax.minorticks_off()
    for d in DS:
        ax.plot(NQ[d], f10[d]["MMD2_meanfield_avg"], marker="*", ms=9, color=INK, mec="white", mew=.5, ls="none", zorder=5); ax.annotate(NICE[d], (NQ[d], f10[d]["MMD2_meanfield_avg"]), xytext={"dwave": (5, 2), "MNIST": (-4, 5), "scale_free": (6, -3), "genomic-805": (6, 1)}[d], ha="right" if d == "MNIST" else "left", textcoords="offset points", fontsize=7)
    ax.plot([], [], marker="*", ms=7, color=INK, ls="none", label="Trained models"); ax.plot([], [], color=GR, lw=1, label="Exact average"); ax.set_xlabel("Number of qubits $n$"); ax.set_ylabel("MMD$^2$ (circuit, sampler)"); ax.legend(loc="lower left", labelspacing=.2, handlelength=1.3); ax.set_ylim(6e-11, 1.5e-5); tag(ax, "a", dx=-34)
    for i, d in enumerate(DS):
        for k, dx, mk in [("k4", -.14, "o"), ("k6", .14, "s")]:
            v = f18[d][k]; bx.plot([i + dx] * 2, [v["TV_mean"], v["TV_max"]], color=SC, lw=1.1); bx.plot(i + dx, v["TV_mean"], marker=mk, color=SC, ms=4.5, ls="none", label=f"Mean, $k={k[1]}$" if i == 0 else None); bx.plot(i + dx, v["TV_max"], marker="_", color=SC, ms=6, mew=1.1, ls="none", label="Maximum" if i == 0 and k == "k6" else None)
            bx.plot([i + dx - .1, i + dx + .1], [v["bound_mean"]] * 2, color=INK, lw=1.4, label="Mean bound" if i == 0 and k == "k4" else None)
    bx.set_yscale("log"); bx.set_ylim(2e-4, 1.6); bx.set_xticks(range(4), [NICE[d].replace("-", "-\n") if d == "scale_free" else NICE[d] for d in DS]); bx.set_xlim(-.5, 3.5); bx.set_ylabel("Total variation, $k$ qubits"); h, l = bx.get_legend_handles_labels(); o = [l.index(s) for s in ["Mean, $k=4$", "Mean, $k=6$", "Maximum", "Mean bound"]]; bx.legend([h[i] for i in o], [l[i] for i in o], loc="upper left", ncol=2, columnspacing=1, handlelength=1.2, labelspacing=.2); tag(bx, "b", dx=-34)
    save(f, "fig2_scaling")

def fig4():
    z = np.load(N + "f24_impute.npz"); r = J(N + "f24_impute.json"); q, c = z["rate"][..., 0].ravel(), z["rate"][..., 1].ravel(); assert len(q) == 12816
    f = plt.figure(figsize=(W, 1.8)); axs = [f.add_axes([.09, .24, .27, .62]), f.add_axes([.56, .24, .185, .62]), f.add_axes([.795, .24, .185, .62])]
    ax = axs[0]; d = 1e3 * (c - q); ax.axhline(0, color=GR, lw=.6, zorder=0); ax.plot(q, d, ls="none", marker=".", ms=1.8, mew=0, color=SC, alpha=.55, rasterized=True); fl = (q >= .5) != (c >= .5); assert fl.sum() == 7
    ax.set_xlabel("$\\Pr(x=1)$, circuit"); ax.set_ylabel(r"Sampler $-$ circuit ($10^{-3}$)"); ax.set_xticks([0, .5, 1], ["0", "0.5", "1"]); ax.set_xlim(0, 1); ax.set_ylim(-10, 10); tag(ax, "a", dx=-28)
    S = [("site", "Site frequencies", CL, "^"), ("circuit", "Circuit", QC, "o"), ("sampler", "Sampler", SC, "o"), ("local", "Local frequencies", CL, "s")]
    for ax, m, s, xl, t in [(axs[1], "acc", 100, "Accuracy (%)", "b"), (axs[2], "nll", 1, "Log loss (bits)", "c")]:
        for i, (k, l, col, mk) in enumerate(S): ax.axhline(i, color="#e4e4e4", lw=.6, zorder=0); ax.errorbar(s * r[k][m], i, xerr=s * r[k][m + "_ci"], color=col, marker=mk, ms=5, lw=1.1)
        ax.set_yticks(range(4), [x[1] for x in S] if t == "b" else []); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.set_ylim(3.5, -.5); ax.set_xlabel(xl); tag(ax, t, dx=-66 if t == "b" else -8)
    axs[1].set_xlim(64, 73); axs[1].set_xticks([65, 70]); axs[2].set_xlim(.75, .9); axs[2].set_xticks([.75, .8, .85, .9], ["0.75", "", "", "0.90"]); axs[2].set_xlim(.745, .905); save(f, "fig4_imputation")

def fig5():
    g = J(A + "f16_kl_trained.json"); C = J(A + "f28_training_kernel.json"); assert set(g) == set(C)
    for k in g: g[k]["vs_data"]["maxent2_data"]["NLL_test"] = C[k]["M_nll"]   # converged maximum-entropy fit
    g = list(g.values()); assert len(g) == 20; ns = [8, 12, 16, 20]
    f, axs = plt.subplots(1, 3, figsize=(W, 2.1), gridspec_kw=dict(width_ratios=[.8, 1, 1.15])); f.subplots_adjust(left=.09, right=.99, bottom=.19, top=.80, wspace=.55); ax = axs[0]
    for v in g: ax.plot(v["n"] + (v["seed"] - 2) * .35, v["KL_QC"], marker="o", ms=3, color=SC, alpha=.45, mew=0, ls="none")
    mu = np.array([np.mean([v["KL_QC"] for v in g if v["n"] == n]) for n in ns]); ax.plot(ns, mu, color=INK, lw=1.2, marker="_", ms=9, mew=1.4); ax.set_ylim(0, .36); ax.set_xticks(ns); ax.set_xlabel("Number of qubits $n$"); ax.set_ylabel(r"$D(p_\mathrm{Q}\Vert p_\mathrm{C})$ (bits)"); tag(ax, "a", dx=-28)
    ax = axs[1]; ax.axhline(0, color=GR, lw=.6)
    for k, col, mk, off, l in [("meanfield", SC, "o", -.75, "Sampler"), ("maxent2_data", CL, "s", .75, "Pairwise max. entropy")]:
        for v in g: ax.plot(v["n"] + off + (v["seed"] - 2) * .2, v["vs_data"]["IQP"]["NLL_test"] - v["vs_data"][k]["NLL_test"], marker=mk, ms=3.2, color=col, ls="none", mew=0, alpha=.9, label=l if v["n"] == 8 and v["seed"] == 0 else None)
    ax.set_xticks(ns); ax.set_xlabel("Number of qubits $n$"); ax.set_ylabel("Likelihood gain (bits)"); ax.set_ylim(-.15, .8); ax.legend(loc="lower center", bbox_to_anchor=(.45, 1.0), labelspacing=.15); tag(ax, "b", dx=-28)
    ax = axs[2]; ax.axhline(0, color=GR, lw=.6); B = ["1.0", "0.5", "0.3", "0.15"]
    for n, off, mk, mfc in [(12, -.14, "s", CL), (16, .14, "D", "white")]:
        for i, b in enumerate(B):
            d = [J(A + f"f19/f19_n{n}_s{s}.json")["runs"][b] for s in range(5)]; y = [e["IQP"]["NLL_test"] - e["Ising_sameobj"]["NLL_test"] for e in d]
            assert all(e["Ising_sameobj"]["train_obj"] < e["IQP"]["train_obj"] for e in d)
            ax.plot(i + off + np.linspace(-.07, .07, 5), y, marker=mk, ms=3.2, mfc=mfc, mec=CL, mew=.8, ls="none", label=f"$n={n}$" if i == 0 else None)
    ax.set_xticks(range(4), ["1", "0.5", "0.3", "0.15"]); ax.set_xlabel("Bandwidth scale"); ax.set_ylabel("Likelihood gain (bits)"); ax.set_ylim(-.2, 1.55); ax.legend(loc="upper right", labelspacing=.15); ax.set_title("Pairwise Ising model,\nsame objective", fontsize=7, pad=3); tag(ax, "c", dx=-28)
    save(f, "fig5_beyond")
for i in (sys.argv[1:] or "12345"): globals()["fig" + i]()
