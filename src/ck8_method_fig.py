"""Method figure: the model shown as what it does to one station's record over two years.

Four panels on a common time axis (illustrative data, fixed seed): retrieve every acquisition, fuse into a site
level, add the change over time, predict with a spread. Drawn 12 in wide for a 7.16 in double-column figure.
Writes results/figures/fig0_method.{pdf,png,tif}. Usage: python ck8_method_fig.py
"""
from __future__ import annotations
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(os.environ.get("MTSPECT_OUT", Path(__file__).resolve().parents[1])) / "results/figures"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#d9d8d4"


def draw():
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0, 24, 95))                      # months
    winter = (np.mod(t, 12) < 3.2) | (np.mod(t, 12) > 10.8)
    level, lev_x = 0.55, 0.38                                 # true level; cross-target adjusted estimate is closer to it
    season = lambda x: 0.22 * np.sin(2 * np.pi * (x - 4.5) / 12)
    noise = np.where(winter, 0.75, 0.28)
    r = level - 0.2 + season(t) * 0.5 + rng.normal(0, noise)
    w = 1 / noise ** 2; size = 10 + 34 * w / w.max()
    L = (w * r).sum() / w.sum()
    tv = np.array([1.5, 4.8, 6.1, 7.4, 8.6, 13.4, 16.9, 18.3, 19.6, 20.8]); yv = level + season(tv) + rng.normal(0, 0.16, len(tv))
    xx = np.linspace(0, 24, 300)

    with plt.rc_context({"font.size": 10.5, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "axes.linewidth": 0.8, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(12, 4.4))
        xs = [0.05, 0.296, 0.542, 0.788]; wd, y0, ht = 0.2, 0.34, 0.5; Lx = L + 0.24  # cross-target level, drawn apart from L for legibility
        axes = [fig.add_axes([x, y0, wd, ht]) for x in xs]
        heads = ["1  Retrieve each acquisition", "2  Fuse into a site level", "3  Change over time", "4  Predictive distribution"]
        for i, (ax, h) in enumerate(zip(axes, heads)):
            ax.set_xlim(0, 24); ax.set_ylim(-1.35, 2.25); ax.set_xticks([0, 6, 12, 18, 24]); ax.set_xticklabels(["Jan", "Jul", "Jan", "Jul", "Jan"], fontsize=9.5)
            ax.set_yticks([]); ax.spines[["top", "right"]].set_visible(False)
            for a, b in [(0, 3.2), (10.8, 15.2), (22.8, 24)]:
                ax.axvspan(a, b, color="#eef1f5", lw=0)
            fig.text(xs[i], y0 + ht + 0.035, h, fontsize=11, fontweight="bold", color=INK, ha="left", va="bottom")
            if i < 3:
                fig.patches.append(matplotlib.patches.FancyArrowPatch((xs[i] + wd + 0.006, y0 + ht / 2), (xs[i + 1] - 0.006, y0 + ht / 2), transform=fig.transFigure,
                                                                      arrowstyle="-|>", mutation_scale=16, lw=1.6, color=MUTED))
        axes[0].set_ylabel("log concentration, target $k$", fontsize=10.5, color=MUTED)

        ax = axes[0]
        ax.scatter(t, r, s=size, color=BLUE, alpha=0.75, lw=0, zorder=3)
        ax.text(0.4, 2.14, "shaded: ice, low sun\n(low precision)", fontsize=9.5, color=MUTED, ha="left", va="top")
        ax.scatter([7.0, 8.6], [-1.08, -1.08], s=[12, 44], color=BLUE, lw=0); ax.text(9.6, -1.08, "size = precision $w_j$", fontsize=9.5, va="center", color=MUTED)

        ax = axes[1]
        ax.scatter(t, r, s=size, color=BLUE, alpha=0.22, lw=0)
        ax.axhline(L, color=BLUE, lw=2.2); ax.text(23.6, L - 0.1, "$L_k$", color=BLUE, fontsize=12, ha="right", va="top")
        ax.axhline(Lx, color=ORANGE, lw=2.2); ax.text(23.6, Lx + 0.08, r"$\tilde{L}_k$", color=ORANGE, fontsize=12, ha="right", va="bottom")
        ins = ax.inset_axes([0.07, 0.72, 0.4, 0.25]); vals = [0.5, 0.2, -0.3, 0.6, 0.1, -0.2, 0.4]
        ins.bar(range(7), vals, color=[ORANGE if j == 0 else "#b9c7d8" for j in range(7)], width=0.75); ins.axhline(0, color=MUTED, lw=0.6)
        ins.set_xticks([]); ins.set_yticks([]); [sp.set_visible(False) for sp in ins.spines.values()]
        ax.text(12.6, 2.05, "site levels of all\nseven targets", fontsize=9.5, color=MUTED, va="top")
        ax.annotate("", xy=(17.5, Lx + 0.06), xytext=(8, 1.25), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.4, connectionstyle="arc3,rad=-0.25"))
        ax.text(14.2, 1.13, "ridge", color=ORANGE, fontsize=10, ha="left")

        ax = axes[2]
        ax.axhline(0, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        ax.plot(xx, season(xx) * 2.2, color=AQUA, lw=2.4); ax.text(6.2, 0.78, r"$\hat{A}_k(s,t)$", color=AQUA, fontsize=12, ha="center")
        ax.text(12, -1.12, "trained on  $y -$ station mean", fontsize=9.5, color=MUTED, ha="center")
        ax.text(0.6, 2.05, "inputs: season, recent\nretrievals minus level", fontsize=9.5, color=MUTED, va="top")

        ax = axes[3]
        mu = Lx + season(xx); sd = 0.3; yv = yv - level + Lx
        ax.fill_between(xx, mu - 1.645 * sd, mu + 1.645 * sd, color=ORANGE, alpha=0.18, lw=0); ax.plot(xx, mu, color=ORANGE, lw=2.4)
        ax.scatter(tv, yv, marker="D", s=30, color=INK, zorder=4)
        ax.scatter([1.4], [2.0], marker="D", s=30, color=INK); ax.text(2.6, 2.0, "in-situ samples", fontsize=9.5, va="center", color=MUTED)
        ax.text(12, -1.12, r"90% interval from $\sigma_k$", fontsize=9.5, color=MUTED, ha="center")

        eq = [r"$r_{jk}=f_k(x_j)$,  cross-fitted" + "\n" + r"$w_{jk}=\exp(-\hat{v}_{jk})$ from quality",
              r"$L_k=\sum_j w_{jk}r_{jk}\,/\,\sum_j w_{jk}$" + "\n" + r"$\tilde{L}_k=\beta_{k0}+\beta_k^{\top}(\bar{r}_1,\ldots,\bar{r}_7)$",
              r"$\hat{A}_k$: boosting on" + "\n" + "within-station variation",
              r"$\mu_k=\tilde{L}_k+\lambda_k\hat{A}_k$" + "\n" + r"$y_k\sim\mathcal{N}(\mu_k,\sigma_k^2)$,  $\sigma_k$ cross-fitted"]
        for x, e in zip(xs, eq):
            fig.text(x, y0 - 0.1, e, fontsize=10.5, color=INK, ha="left", va="top", linespacing=1.5)
        fig.text(0.5, 0.012, "Chosen on the validation fold: level estimator (mean, precision-weighted, median), use of the cross-target level, $\\lambda_k\\in\\{0,\\,0.5,\\,1\\}$.  In-situ values: training labels only.", fontsize=9.3, color=MUTED, ha="center", va="bottom")
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / "fig0_method.pdf", facecolor="white"); fig.savefig(FIG / "fig0_method.png", dpi=300, facecolor="white")
        fig.savefig(FIG / "fig0_method.tif", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
        plt.close(fig); print("wrote fig0_method.pdf, .png, .tif")


if __name__ == "__main__":
    draw()
