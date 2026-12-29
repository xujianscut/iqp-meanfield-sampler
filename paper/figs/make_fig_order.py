"""Figure 3 of the article (total variation on 4 qubits against n for gates up to order p) and the log-log slopes quoted in the text."""
import json, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "font.size": 7.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})
O = os.path.dirname(os.path.abspath(__file__)) + "/"; d = json.load(open(O + "../../analysis/f27_order_scaling.json")); assert len(d) == 11
f, ax = plt.subplots(figsize=(3.2, 2.35)); f.subplots_adjust(left=.17, right=.97, bottom=.18, top=.97)
for p, c, mk, dg in [(2, "#257de0", "o", .97), (3, "#6a4ce2", "s", 1.0), (4, "#f47230", "^", 1.03)]:
    k = sorted((int(s.split("_n")[1]), v) for s, v in d.items() if s.startswith(f"p{p}_")) if False else sorted([(int(s.split("_n")[1]), v) for s, v in d.items() if s.startswith(f"p{p}_")], key=lambda t: t[0])
    n = np.array([a for a, _ in k]); y = np.array([v["TV"] for _, v in k]); e = np.array([v["se"] for _, v in k]); W = y / e
    X = np.stack([np.ones(len(n)), np.log(n)], 1); C = np.linalg.inv(X.T @ (W[:, None] ** 2 * X)); b = C @ X.T @ (W ** 2 * np.log(y)); print(p, "slope", b[1], "+-", C[1, 1] ** .5, "reps", {v["reps"] for _, v in k}, "noise/TV", [round(v["noise"] / v["TV"], 3) for _, v in k])
    ax.errorbar(n * dg, y, yerr=e, color=c, marker=mk, ms=4, lw=1, ls="-", label=f"$p={p}$")
x = np.array([25, 400]); ax.plot(x, .55 / x, color="#666666", lw=.9, ls=(0, (4, 2)), label="Slope $-1$")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks([25, 50, 100, 200, 400], ["25", "50", "100", "200", "400"]); ax.minorticks_off(); ax.set_xlabel("Number of qubits $n$"); ax.set_ylabel("Total variation, 4 qubits"); ax.legend(loc="lower left", labelspacing=.25)
f.savefig(O + "fig_order.pdf")
