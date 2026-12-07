"""Draw Figs. 2 and 3 of the paper from the result files.
Usage: python make_figures.py <results_dir> <figures_dir>"""
import json, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDS = ["clean", "T0.5", "T1", "A0.5", "A1", "A1_r20", "A1_r50", "A1_r100", "A1_r200"]
XL = ["clean", "T.5", "T1", "A.5", "A1", "r20", "r50", "r100", "r200"]
MODELS = [("pd12_svm", "PD-12 + SVM"), ("tdms_1nn", "TDMS + 1-NN"), ("sarnet", "SAR-Net"),
          ("sarnet_ca", "CA-SAR-Net"), ("sarnet_rcm", "RC-SAR-Net")]
COL = {"pd12_svm": "#8c8c8c", "tdms_1nn": "#5b7fa6", "sarnet": "#c9a227", "sarnet_ca": "#7a9e6b", "sarnet_rcm": "#c0392b"}
MK = {"pd12_svm": "s", "tdms_1nn": "D", "sarnet": "v", "sarnet_ca": "^", "sarnet_rcm": "o"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight"})


def fig_robustness(R, out):
    S = json.load(open(f"{R}/summary.json"))["random"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, (t, title) in zip(axs, [("carnatic", "Carnatic, 40 rāgas"), ("hindustani", "Hindustani, 30 rāgas")]):
        x = np.arange(len(CONDS))
        for m, lab in MODELS:
            mu = [100 * np.mean(S[t]["acc"][m][c]) for c in CONDS]
            sd = [100 * np.std(S[t]["acc"][m][c], ddof=1) for c in CONDS]
            ax.errorbar(x, mu, yerr=sd, color=COL[m], marker=MK[m], lw=1.8 if m == "sarnet_rcm" else 0.9,
                        ms=5 if m == "sarnet_rcm" else 4, capsize=1.5, label=lab)
        for xv in (0.5, 2.5, 4.5):
            ax.axvline(xv, color="#dddddd", lw=0.6, zorder=0)
        ax.set_xticks(x); ax.set_xticklabels(XL); ax.set_title(title, loc="left"); ax.set_ylim(0, 100)
    axs[0].set_ylabel("Accuracy (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.5, 0.085, "Test condition: T tonic grid, A concert-pitch grid (strength 0.5 or 1); r = A1 with retune time in ms",
             ha="center")
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(f"{out}/fig2_robustness.png"); plt.close(fig)


def offset_table(R):
    """Accuracy under full concert-grid correction by |theta| bin, pooled over seeds -> acc_by_offset.csv."""
    th = pd.read_csv(f"{R}/theory_shifted.csv"); rows = []
    runs = [(f"{R}/ijcis_random_s0.json", f"{R}/ijcis_random_s0_rcm.json"),
            (f"{R}/ijcis_random_s1_main.json", None), (f"{R}/ijcis_random_s2_main.json", None)]
    for f, g in runs:
        A = json.load(open(f)); G = json.load(open(g)) if g else None
        for t in ["carnatic", "hindustani"]:
            tt = th[th.trad == t].reset_index(drop=True); y = np.array(A[t]["y"]); P = dict(A[t]["pred"])
            if G: P.update(G[t]["pred"])
            for m, _ in MODELS:
                ok = np.array(P[m]["A1"]) == y; okc = np.array(P[m]["clean"]) == y
                rows += [dict(trad=t, model=m, absth=abs(tt.theta[i]), cross=tt.cross[i], ok=ok[i], okc=okc[i]) for i in range(len(y))]
    df = pd.DataFrame(rows); df["bin"] = pd.cut(df.absth, [0, 10, 20, 30, 40, 50.01], right=False, labels=False)
    agg = df.groupby(["trad", "model", "bin"]).agg(acc=("ok", "mean"), accc=("okc", "mean"), n=("ok", "size"),
                                                   cross=("cross", "mean")).reset_index()
    agg.to_csv(f"{R}/acc_by_offset.csv", index=False)
    return agg


def fig_offset(R, out):
    agg = offset_table(R); xc = np.array([5, 15, 25, 35, 45])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, t, L in zip(axs, ["carnatic", "hindustani"], "ab"):
        cr = agg[(agg.trad == t) & (agg.model == "pd12_svm")].sort_values("bin")
        a2 = ax.twinx(); a2.bar(xc, 100 * cr.cross.values, width=7, color="#e6e6e6"); a2.set_ylim(0, 100)
        a2.set_ylabel("Frames changing svara (%)", color="#777777"); ax.set_zorder(a2.get_zorder() + 1); ax.patch.set_visible(False)
        for m, lab in MODELS:
            d = agg[(agg.trad == t) & (agg.model == m)].sort_values("bin")
            ax.plot(xc, 100 * d.acc.values, color=COL[m], marker=MK[m], lw=1.8 if m == "sarnet_rcm" else 0.9, label=lab)
        n = (cr.n.values // 3)
        ax.set_xticks(xc); ax.set_xticklabels([f"{a}–{a + 10}\n(n={k})" for a, k in zip(range(0, 50, 10), n)])
        ax.set_title(f"{t.capitalize()}: accuracy falls with grid offset", loc="left"); ax.set_ylim(0, 100)
        ax.text(-0.15, 1.04, L, transform=ax.transAxes, fontweight="bold", fontsize=9)
    axs[0].set_ylabel("Accuracy at A1 (%)")
    fig.supxlabel("Offset |θ| between concert-pitch and tonic grids (cents)", y=0.1)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(f"{out}/fig3_offset.png"); plt.close(fig)


if __name__ == "__main__":
    fig_robustness(sys.argv[1], sys.argv[2]); fig_offset(sys.argv[1], sys.argv[2])
