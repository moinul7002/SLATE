"""CK8: result figures of the manuscript from the plan R1 scores (score_plan.py). Fits nothing; scope S1 in FIXES.md.

fig1_models      paired CRPS difference of every comparison row to SLATE, per protocol   (plan_ablation.csv)
fig2_reliability observed minus nominal coverage, per protocol                          (plan_metrics_target.csv)
fig3_ablation    paired CRPS difference of every ablation row to SLATE, per protocol    (plan_ablation.csv)
Five protocols in a 2 x 3 grid; the legend takes the sixth cell.
Usage: python ck8_figures.py
"""
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ck9_tables import ABL, P, PROT, REF, RES, SAT, crps_verdict, differences_to_slate

FIG = RES / "figures"
BLUE, ORANGE, AQUA, YELLOW = "#3d5a99", "#c8553d", "#1f8a8a", "#b8862b"  # the palette of the framework figure (ck8e_framework.py)
INK, MUTED, GRID, SURFACE = "#1b2a41", "#5c677d", "#e4e3df", "#ffffff"  # white page for print
plt.rcParams.update({"font.family": "Arial", "font.size": 10.5, "pdf.fonttype": 42, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 6})
STYLE = {"ahead": (BLUE, "o", "SLATE better"), "behind": (ORANGE, "s", "other row better"), "ns": (MUTED, "D", "not established")}


def plain(label):
    """Row label of the tables without LaTeX."""
    return re.sub(r"\\textbf\{(.*?)\}", r"\1", label).replace(r"$^{\dagger}$", " (in situ)").replace("$-$", "\u2212")


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight"); plt.close(fig); print("wrote", name)


def legend_cell(axes, handles, labels):
    """The cells of the grid without a protocol hold the legend."""
    spare = axes.ravel()[len(PROT):]; assert len(spare) == 1, "the grid has one spare cell for the legend"
    spare[0].axis("off"); spare[0].legend(handles, labels, frameon=False, loc="center", fontsize=10.5)


def differences(name, rows):
    """CRPS of each row minus SLATE with its 95% interval; colour and marker give the verdict."""
    ab = differences_to_slate()
    fig, axes = plt.subplots(2, 3, figsize=(12, 0.56 * len(rows) + 2.4), sharey=True)
    for ax, (p, title) in zip(axes.ravel(), PROT.items()):
        ax.axvline(0, color=MUTED, linewidth=1)
        for y, (m, *_) in enumerate(reversed(rows)):
            if (p, m) in ab.index:
                r = ab.loc[(p, m)]; colour, mk, lab = STYLE[crps_verdict(r)]
                ax.errorbar(r.d_crps, y, xerr=[[r.d_crps - r.crps_lo], [r.crps_hi - r.d_crps]], fmt=mk, color=colour, ecolor=colour, elinewidth=1.4, capsize=0, label=lab)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([plain(l) for _, l, *_ in reversed(rows)]); ax.set_title(title, loc="left", fontsize=11); ax.grid(axis="y", visible=False); ax.margins(x=0.08)
    seen = {}
    for ax in axes.ravel():
        seen.update(dict(zip(*ax.get_legend_handles_labels()[::-1])))
    order = [l for *_, l in STYLE.values() if l in seen]
    legend_cell(axes, [seen[l] for l in order], order)
    fig.supxlabel("CRPS of the row minus CRPS of SLATE (95% interval)", fontsize=10.5, color=MUTED); fig.tight_layout()
    save(fig, name)


def reliability():
    mt = pd.read_csv(RES / "plan_metrics_target.csv")
    show = [(P, BLUE, "o"), ("GP_fusion", AQUA, "^"), ("B_gbm_all_land_img", ORANGE, "s"), ("B_MDN", YELLOW, "D")]
    names = {m: plain(l) for m, l, *_ in SAT}; cov = [f"cov{q}" for q in range(10, 100, 10)]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True); q = np.arange(10, 100, 10) / 100
    for ax, (p, title) in zip(axes.ravel(), PROT.items()):
        d = mt[(mt.protocol == p) & (mt.n >= 200)].groupby("model")[cov].mean()  # the targets of the macro scores
        ax.axhline(0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))  # observed minus nominal: the diagonal of a reliability diagram, flattened
        for m, colour, mk in show:
            ax.plot(q, d.loc[m].to_numpy() - q, color=colour, marker=mk, markersize=5, linewidth=1.6, label=names[m])
        ax.set_title(title, loc="left", fontsize=11); ax.set_xlim(0, 1); ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    lim = max(abs(v) for ax in axes.ravel() for v in ax.get_ylim()); axes[0][0].set_ylim(-lim, lim)
    fig.supxlabel("nominal coverage of the central interval", fontsize=10.5, color=MUTED); fig.supylabel("observed minus nominal coverage", fontsize=10.5, color=MUTED)
    axes[0][2].tick_params(labelbottom=True)  # nothing is plotted below it
    legend_cell(axes, *axes[0][0].get_legend_handles_labels()); fig.tight_layout()
    save(fig, "fig2_reliability")


if __name__ == "__main__":
    differences("fig1_models", SAT[1:] + REF); reliability(); differences("fig3_ablation", ABL)
