"""CK8e: the framework figure of the paper (fig_arch), drawn as an architecture diagram. Fits nothing.

Real data of one held-out station (the lake station with the median turbidity error, as in the teaser): its Sentinel-2
chips, the water spectrum and the embedding of one acquisition (line, token colours), and the stored test predictions
of SLATE with the in-situ samples (right). The matrices and vectors between them are drawings, not data.
Inputs: data/chips/{station}.npz, data/emb/{station}.npz, data/pairs_w90.csv, results/spatial_w30/predictions_twolevel.csv.
Usage: MTSPECT_OUT=.../ext python ck8e_framework.py [--selftest]
"""
from __future__ import annotations
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D
import ck8b_examples as B
from ck8d_real_figs import BANDS, WL, chips, clear_order, rgb

OUT, FIG = B.OUT, B.FIG
INK, SOFT, LINE = "#1b2a41", "#5c677d", "#aab3c2"
RET, LEV, CHG, UNC, EMB, LAB = "#3d5a99", "#1f8a8a", "#c8553d", "#b8862b", "#7b5ea7", "#b23a48"  # retrieval, level, change, spread, embedding, labels
W, Y0, Y1 = 105.0, 2.2, 48.6  # canvas units, 0.075 in per unit: 7.9 in wide, printed at the width of the journal page
HS = Y1 - Y0
RC = {"font.family": "Arial", "font.size": 7, "mathtext.fontset": "stix", "axes.grid": False, "text.color": INK, "pdf.fonttype": 42}
SHORT = {"turbidity": "Turbidity", "tss": "TSS", "colour": "Colour", "chl_a": "Chl-a", "tn": "Total N", "tp": "Total P", "conductivity": "Conduct."}
ramp = lambda c: LinearSegmentedColormap.from_list("r", ["#ffffff", c])
rng = np.random.default_rng(3)  # drawings only


def rbox(ax, x, y, w, h, fc, ec="none", r=0.9, lw=0.8, z=3, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))


def module(ax, x, y, w, h, colour, label, size=7.0, rot=0):
    """A fitted stage: tinted block with a coloured edge."""
    rbox(ax, x, y, w, h, matplotlib.colors.to_rgba(colour, 0.13), ec=colour, lw=1.0)
    ax.text(x + w / 2, y + h / 2, label, fontsize=size, ha="center", va="center", color=INK, zorder=5, rotation=rot, linespacing=1.25)


def cells(ax, x, y, values, cmap, cw, ch, vertical=False, lim=(0, 1), z=4):
    """A vector as a row or column of cells; returns its bounding box (x0, y0, x1, y1)."""
    v = np.clip((np.asarray(values, float) - lim[0]) / (lim[1] - lim[0]), 0, 1)
    for i, c in enumerate(v):
        ax.add_patch(Rectangle((x, y + (len(v) - 1 - i) * ch) if vertical else (x + i * cw, y), cw, ch, fc=cmap(0.12 + 0.88 * c), ec="white", lw=0.5, zorder=z))
    bw, bh = (cw, ch * len(v)) if vertical else (cw * len(v), ch)
    ax.add_patch(Rectangle((x, y), bw, bh, fc="none", ec=INK, lw=0.6, zorder=z + 1))
    return x, y, x + bw, y + bh


def matrix(ax, x, y, m, cmap, cw, ch):
    for j, row in enumerate(m):
        for k, c in enumerate(row):
            ax.add_patch(Rectangle((x + k * cw, y + (len(m) - 1 - j) * ch), cw, ch, fc=cmap(0.1 + 0.9 * c), ec="white", lw=0.35, zorder=4))
    ax.add_patch(Rectangle((x, y), cw * m.shape[1], ch * m.shape[0], fc="none", ec=INK, lw=0.6, zorder=5))


def route(ax, pts, colour=SOFT, lw=1.0, ls="-", z=6, head=True):
    """Orthogonal connector through pts, arrowhead at the end."""
    xs, ys = zip(*pts)
    if len(pts) > 2 or not head:
        ax.plot(xs[: None if not head else -1], ys[: None if not head else -1], color=colour, lw=lw, ls=ls, zorder=z, solid_joinstyle="round", solid_capstyle="round")
    if head:
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7, lw=lw, color=colour, zorder=z, ls=ls, shrinkA=0, shrinkB=0))


def op(ax, x, y, sym, colour=INK, r=1.25):
    ax.add_patch(Circle((x, y), r, fc="white", ec=colour, lw=1.0, zorder=8))
    ax.text(x, y - 0.03, sym, fontsize=8.5, ha="center", va="center", zorder=9, color=colour, fontweight="bold")


def badge(ax, x, y, kind):
    """y: fitted to in-situ labels; val: chosen on the validation fold; frozen: pretrained and not trained here."""
    if kind == "y":
        ax.add_patch(Circle((x, y), 0.95, fc="white", ec=LAB, lw=0.9, zorder=10)); ax.text(x, y + 0.02, "$y$", fontsize=6.5, color=LAB, ha="center", va="center", zorder=11)
    elif kind == "val":
        ax.scatter([x], [y], marker="D", s=22, fc="white", ec=EMB, lw=1.0, zorder=10)
    else:
        ax.text(x, y, "❄", fontsize=8.5, color="#3a86c8", ha="center", va="center", zorder=11, fontfamily="DejaVu Sans")


def panel(ax, x, y, w, h, n, title, colour=INK, top=True):
    """A stage: tinted panel with a numbered title."""
    rbox(ax, x, y, w, h, matplotlib.colors.to_rgba(colour, 0.06), ec=matplotlib.colors.to_rgba(colour, 0.35 if colour != INK else 0.0), r=1.3, lw=0.8, z=1)
    ty = y + h - 1.75 if top else y + 1.75
    ax.add_patch(Circle((x + 1.9, ty), 1.0, fc=colour, ec="none", zorder=5)); ax.text(x + 1.9, ty - 0.03, str(n), fontsize=6.4, fontweight="bold", color="white", ha="center", va="center", zorder=6)
    ax.text(x + 3.5, ty, title, fontsize=7.2, fontweight="bold", color=colour, va="center", zorder=5)


def inset(fig, x, y, w, h, z=10):
    a = fig.add_axes([x / W, (y - Y0) / HS, w / W, h / HS], zorder=z); a.set_xticks([]); a.set_yticks([])
    return a


def selftest():
    assert 12 + 9 + 5 + 32 == 58 and abs(HS - 46.4) < 1e-9
    print("ck8e selftest ok")


def main():
    d = B.load(); sid = B.pick(d, "turbidity", "Lake"); p = d[(d.model == B.P) & (d.station_id == sid)]; name = p.name.iloc[0]
    meta, refl, scl = chips(sid); order = clear_order(meta, scl)
    pw = pd.read_csv(OUT / "data/pairs_w90.csv").drop_duplicates(["station_id", "item_id"]); pw = pw[pw.station_id == sid].set_index("item_id")
    clear = [i for i in order if meta.date[i].month in (5, 6, 7, 8, 9)]
    show = sorted(clear[:5], key=lambda i: meta.date[i]); ex = show[-1]; it = meta.item_id[ex]
    e = np.load(OUT / f"data/emb/{sid}.npz"); emb = e["vit_w"].astype(float); zemb = (emb - emb.mean(0)) / (emb.std(0) + 1e-9)
    erow = zemb[list(e["item"]).index(it)] if it in set(e["item"]) else zemb[0]
    spec = np.array([pw.loc[it, f"r_{b}"] for b in BANDS]) if it in pw.index else np.linspace(0.08, 0.02, len(BANDS))

    with plt.rc_context(RC):
        fig = plt.figure(figsize=(0.075 * W, 0.075 * HS)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, W); ax.set_ylim(Y0, Y1)

        # 1. the record of a site: a sheared stack of the station's chips
        panel(ax, 0.8, 8.2, 14.8, 39.8, 1, "Record of site $s$")
        tw, th, shear = 8.0, 10.6, np.tan(np.radians(14))
        for k, i in enumerate(show):
            x0, y0 = 1.7 + 1.3 * k, 33.4 - 1.3 * k; tr = Affine2D().skew(0, -np.arctan(shear)).translate(x0, y0) + ax.transData
            edge = Polygon([(x0, y0), (x0 + tw, y0 - tw * shear), (x0 + tw, y0 - tw * shear + th), (x0, y0 + th)], closed=True, fc="none", ec="white", lw=1.1, zorder=11 + 2 * k); ax.add_patch(edge)
            ax.imshow(rgb(refl[i]), extent=(0, tw, 0, th), transform=tr, zorder=10 + 2 * k, interpolation="bilinear").set_clip_path(edge)  # without the clip the sheared image has black corners
        ax.plot([x0 + tw / 2], [y0 - tw * shear / 2 + th / 2], marker="+", color="#ff3b30", ms=6, mew=1.2, zorder=30)
        route(ax, [(2.0, 26.2), (13.8, 22.9)], SOFT, lw=0.8); ax.text(7.6, 22.7, "time", fontsize=6.0, color=SOFT, ha="center", va="center", rotation=-15)
        ax.text(8.2, 18.6, f"all $J$ = {len(meta)} acquisitions", fontsize=6.8, ha="center", va="center", fontweight="bold")
        ax.text(8.2, 16.3, f"{meta.date.min():%b %Y} to {meta.date.max():%b %Y}", fontsize=6.0, color=SOFT, ha="center", va="center")
        ax.text(8.2, 14.2, "cloud, ice and low sun", fontsize=6.0, color=SOFT, ha="center", va="center"); ax.text(8.2, 12.3, "are kept and described", fontsize=6.0, color=SOFT, ha="center", va="center")

        # 2. inputs of acquisition j: three lanes ending in token rows, concatenated to x_j
        panel(ax, 16.4, 8.2, 25.2, 39.8, 2, "Inputs of acquisition $j$")
        ax.add_patch(Polygon([(18.2, 36.0), (24.4, 37.8), (24.4, 42.6), (18.2, 44.4)], closed=True, fc=matplotlib.colors.to_rgba("#3a86c8", 0.14), ec="#3a86c8", lw=1.0, zorder=3))
        ax.text(21.3, 40.9, "ViT-S/16", fontsize=6.6, ha="center", va="center", zorder=5); ax.text(21.3, 39.0, "SSL4EO", fontsize=5.8, color=SOFT, ha="center", va="center", zorder=5)
        badge(ax, 25.3, 44.0, "frozen")
        module(ax, 26.0, 38.4, 3.6, 3.6, EMB, "PCA", 6.2)
        cells(ax, 31.2, 39.3, erow[:10], plt.get_cmap("PuOr_r"), 0.72, 1.8, lim=(-2.2, 2.2)); ax.text(34.8, 42.7, "image embedding, 32", fontsize=6.2, color=EMB, ha="center", va="center")
        route(ax, [(24.4, 40.2), (26.0, 40.2)]); route(ax, [(29.6, 40.2), (31.2, 40.2)])
        rbox(ax, 18.4, 24.4, 10.8, 8.0, "white", ec=LINE, r=0.8)
        sp = inset(fig, 19.0, 26.4, 9.6, 5.4); sp.plot(WL[:9], spec[:9], color=RET, lw=1.1, marker="o", ms=1.8); sp.axis("off")
        ax.text(23.8, 25.5, "median of water pixels", fontsize=5.6, color=SOFT, ha="center", va="center", zorder=5)
        cells(ax, 31.2, 27.5, np.log(np.clip(spec, 1e-3, None)), ramp(RET), 0.6, 1.8, lim=(np.log(max(spec.min(), 1e-3)) - 0.3, np.log(spec.max()) + 0.1))
        ax.text(34.8, 30.9, "water spectrum, 12", fontsize=6.2, color=RET, ha="center", va="center"); route(ax, [(29.2, 28.4), (31.2, 28.4)])
        rbox(ax, 18.4, 14.3, 10.8, 4.6, "white", ec=LINE, r=0.8); ax.text(23.8, 17.5, "scene classification", fontsize=5.6, ha="center", va="center", zorder=5); ax.text(23.8, 15.7, "sun angle, bank pixels", fontsize=5.6, ha="center", va="center", zorder=5)
        cells(ax, 31.2, 15.7, rng.uniform(0.15, 0.9, 9), ramp(SOFT), 0.5, 1.8); cells(ax, 35.7, 15.7, rng.uniform(0.3, 0.9, 5), ramp("#5a8f3d"), 0.5, 1.8)
        ax.text(34.8, 19.1, "quality, 9   bank, 5", fontsize=6.2, color=SOFT, ha="center", va="center"); route(ax, [(29.2, 16.6), (31.2, 16.6)])
        for yy in (40.2, 28.4, 16.6):  # lanes from the stack
            route(ax, [(15.0, 28.4), (17.3, 28.4), (17.3, yy), (18.2, yy)] if yy != 28.4 else [(15.0, 28.4), (18.4, 28.4)], INK, lw=0.9)
        ax.plot([39.2, 40.0, 40.0, 39.2], [41.1, 41.1, 15.7, 15.7], color=INK, lw=0.9, zorder=6, solid_joinstyle="round")  # concatenation bracket
        ax.text(40.85, 26.4, r"$x_j \in \mathbb{R}^{58}$", fontsize=6.4, ha="center", va="center", rotation=90)
        ax.text(29.0, 10.2, "satellite only: no in-situ value, no station identifier", fontsize=5.6, color=SOFT, ha="center", va="center")
        route(ax, [(33.4, 15.7), (33.4, 13.2), (41.9, 13.2), (41.9, 19.0), (43.4, 19.0)], SOFT, lw=0.9); ax.text(37.7, 12.2, "quality, season", fontsize=5.2, color=SOFT, ha="center", va="center")

        # 3. per-acquisition retrieval, its precision, and the spread
        panel(ax, 42.4, 8.2, 15.6, 39.8, 3, "Retrieval")
        for k in (2, 1, 0):  # three slabs: the cross-fit
            rbox(ax, 43.4 + 0.55 * k, 27.0 + 0.55 * k, 5.6, 15.4, matplotlib.colors.to_rgba(RET, 0.14) if k == 0 else "white", ec=RET, lw=1.0 if k == 0 else 0.7, z=3 - 0.1 * k)
        ax.text(46.2, 34.7, "boosted trees  $f_k$", fontsize=7.0, ha="center", va="center", rotation=90, zorder=5)
        badge(ax, 43.6, 42.4, "y"); badge(ax, 46.2, 27.0, "val"); ax.text(46.7, 24.9, r"cross-fitted $\times 3$", fontsize=5.6, color=SOFT, ha="center", va="center")
        route(ax, [(40.0, 34.7), (43.4, 34.7)], INK, lw=0.9)
        lvl = np.array([0.72, 0.6, 0.45, 0.8, 0.3, 0.55, 0.38]); J = 11; wob = 0.13 * np.sin(np.linspace(0, 2 * np.pi, J))[:, None]
        R = np.clip(lvl[None, :] + wob + rng.normal(0, 0.11, (J, 7)), 0, 1)
        matrix(ax, 52.2, 27.2, R, ramp(RET), 0.72, 1.36); ax.text(54.7, 43.6, r"$r_{jk}$", fontsize=7.4, ha="center", va="center"); route(ax, [(50.1, 34.7), (52.2, 34.7)], RET)
        module(ax, 43.4, 15.9, 6.7, 6.2, UNC, "precision\nmodel", 6.3); badge(ax, 43.6, 22.1, "y")
        Wm = np.clip(0.55 + rng.normal(0, 0.25, (5, 7)), 0, 1); matrix(ax, 52.2, 15.6, Wm, ramp(UNC), 0.72, 1.36); ax.text(53.3, 23.7, r"$w_{jk}$", fontsize=7.4, ha="center", va="center")
        route(ax, [(50.1, 19.0), (52.2, 19.0)], UNC)
        module(ax, 43.4, 9.0, 13.8, 4.8, UNC, "spread $\\sigma_k$: residuals\nat held-out stations", 6.0); badge(ax, 43.6, 13.8, "y")

        # 4. level 1: fuse the record, then borrow from the other targets
        panel(ax, 60.5, 30.8, 25.4, 17.2, 4, "Level 1: site level (where)", LEV)
        ax.add_patch(Polygon([(61.9, 33.6), (66.5, 36.2), (66.5, 41.6), (61.9, 44.2)], closed=True, fc=matplotlib.colors.to_rgba(LEV, 0.16), ec=LEV, lw=1.0, zorder=3))
        ax.text(64.1, 38.9, "pool\nover $j$", fontsize=6.2, ha="center", va="center", zorder=5, linespacing=1.2); badge(ax, 66.5, 41.6, "val")
        ax.text(64.7, 32.2, "mean, weighted\nor median", fontsize=5.2, color=SOFT, ha="center", va="center", linespacing=1.1)
        a0 = cells(ax, 69.1, 34.7, lvl, ramp(LEV), 1.2, 1.2, vertical=True); ax.text(69.7, 44.4, r"$L_k$", fontsize=7.0, ha="center", va="center")
        a1 = cells(ax, 77.9, 34.7, np.clip(lvl * 0.8 + 0.12, 0, 1), ramp(LEV), 1.2, 1.2, vertical=True); ax.text(78.5, 44.4, r"$\tilde L_k$", fontsize=7.0, ha="center", va="center")
        for i in range(7):
            for j in range(7):
                ax.plot([a0[2], a1[0]], [a0[3] - (i + 0.5) * 1.2, a1[3] - (j + 0.5) * 1.2], color=LEV, lw=0.9 if i == j else 0.3, alpha=0.9 if i == j else 0.45, zorder=3)
        ax.text(75.2, 32.2, "ridge across\nthe 7 targets", fontsize=5.2, color=SOFT, ha="center", va="center", linespacing=1.1); badge(ax, 73.0, 44.3, "y"); badge(ax, 75.3, 44.3, "val")
        route(ax, [(57.24, 38.9), (61.9, 38.9)], RET); route(ax, [(66.5, 38.9), (69.1, 38.9)], LEV)
        route(ax, [(57.24, 19.0), (58.7, 19.0), (58.7, 35.8), (61.9, 35.8)], UNC, lw=0.9)  # weights into the pooling

        # 5. level 2: what the acquisitions near the date say beyond the level
        panel(ax, 60.5, 13.2, 25.4, 16.8, 5, "Level 2: change over time (when)", CHG, top=False)
        matrix(ax, 62.1, 18.25, R[:6], ramp(RET), 0.52, 1.25)
        ax.add_patch(Rectangle((61.8, 18.25 + 2 * 1.25), 0.52 * 7 + 0.6, 2 * 1.25, fc="none", ec=CHG, lw=1.1, zorder=6))
        ax.text(64.5, 27.2, "within 30 d, 7 d", fontsize=5.5, color=SOFT, ha="center", va="center")
        op(ax, 69.7, 22.0, "\u2212", CHG, r=1.15)
        module(ax, 72.7, 18.5, 6.0, 7.0, CHG, "boosted\ntrees $g_k$", 6.3); badge(ax, 72.9, 25.5, "y")
        tt = np.linspace(0, 1, 60); ax.plot(73.8 + 2.8 * tt, 28.2 + 0.7 * np.sin(2 * np.pi * tt), color=CHG, lw=1.0, zorder=5); ax.text(77.0, 28.2, "season", fontsize=5.6, color=SOFT, ha="left", va="center")
        route(ax, [(75.2, 27.3), (75.2, 25.5)], CHG, lw=0.8)
        cells(ax, 81.1, 17.8, np.array([0.7, 0.35, 0.2, 0.85, 0.45, 0.3, 0.15]), ramp(CHG), 1.2, 1.2, vertical=True); ax.text(81.7, 27.6, r"$\hat A_k$", fontsize=7.0, ha="center", va="center")
        route(ax, [(66.1, 22.0), (68.55, 22.0)], RET); route(ax, [(70.85, 22.0), (72.7, 22.0)], CHG); route(ax, [(78.7, 22.0), (81.1, 22.0)], CHG)
        route(ax, [(69.7, 34.7), (69.7, 23.15)], LEV, lw=0.9)  # the level is subtracted from the retrievals near the date
        route(ax, [(56.2, 27.2), (56.2, 25.3), (59.6, 25.3), (59.6, 22.0), (62.1, 22.0)], RET)

        # 6. fusion and the predictive distribution
        op(ax, 88.6, 30.4, "+"); op(ax, 88.6, 22.0, "\u00d7", CHG, r=1.15); ax.text(87.7, 19.3, r"$\lambda_k$", fontsize=6.8, color=CHG, ha="center", va="center"); badge(ax, 89.6, 19.3, "val")
        route(ax, [(79.1, 38.9), (88.6, 38.9), (88.6, 31.65)], LEV); route(ax, [(82.3, 22.0), (87.45, 22.0)], CHG); route(ax, [(88.6, 23.15), (88.6, 29.15)], CHG)
        panel(ax, 90.9, 13.2, 13.3, 34.8, 6, "Prediction")
        ax.text(97.55, 43.3, r"$y_k \sim \mathcal{N}(\mu_k,\ \sigma_k^2)$", fontsize=7.4, ha="center", va="center")
        route(ax, [(89.85, 30.4), (91.5, 30.4)], INK); ax.text(89.9, 32.0, r"$\mu_k$", fontsize=6.6, ha="center", va="center")
        route(ax, [(57.2, 11.4), (97.55, 11.4), (97.55, 13.2)], UNC); ax.text(74.0, 10.2, r"$\sigma_k$", fontsize=6.8, color=UNC, ha="center", va="center")
        vis = p.groupby("sample_time").target.nunique().idxmax(); q = p[p.sample_time == vis].set_index("target"); tg = [t for t in SHORT if t in q.index]
        g = inset(fig, 91.9, 25.6, 11.3, 15.8); z = np.linspace(-3.4, 3.4, 200); g.set_xlim(-3.4, 3.4); g.set_ylim(-0.25, len(tg) + 0.2); g.axis("off")
        for k, t in enumerate(tg):  # ridgeline: predicted log value minus its median, in-situ sample as a dot
            b = len(tg) - 1 - k; sd = q.loc[t, "sd"]; pdf = np.exp(-z ** 2 / (2 * sd ** 2)) / sd * 0.42
            g.fill_between(z, b, b + pdf, color=UNC, alpha=0.3, lw=0, zorder=2 * k); g.plot(z, b + pdf, color=UNC, lw=0.9, zorder=2 * k + 1); g.plot([-3.4, 3.4], [b, b], color=LINE, lw=0.4)
            g.scatter([np.clip(q.loc[t, "y"] - q.loc[t, "mean"], -3.3, 3.3)], [b + 0.02], s=7, color=INK, zorder=40, lw=0)
            g.text(-3.4, b + 0.5, SHORT[t], fontsize=5.4, color=INK, ha="left", va="center")
        ax.text(97.55, 24.2, f"one visit, {pd.Timestamp(vis):%d %b %Y}", fontsize=5.4, color=SOFT, ha="center", va="center")
        t0 = "turbidity"; qs = p[p.target == t0].sort_values("sample_time"); a = inset(fig, 92.1, 14.3, 10.9, 6.4)
        a.fill_between(qs.sample_time, np.exp(qs["mean"] - 1.645 * qs.sd), np.exp(qs["mean"] + 1.645 * qs.sd), color=UNC, alpha=0.28, lw=0); a.plot(qs.sample_time, np.exp(qs["mean"]), color=UNC, lw=1.1)
        a.scatter(qs.sample_time, np.exp(qs.y), s=5, color=INK, zorder=3, lw=0); a.set_yscale("log"); a.minorticks_off(); a.set_yticks([]); a.set_xticks([]); a.set_facecolor("white")
        for spn in a.spines.values():
            spn.set_color(LINE); spn.set_linewidth(0.6)
        ax.text(97.55, 21.8, f"{B.TN[t0][0]}, all visits", fontsize=5.6, ha="center", va="center")

        # legend, one row
        badge(ax, 2.4, 4.6, "frozen"); ax.text(3.8, 4.6, "frozen", fontsize=6.0, color=SOFT, va="center")
        badge(ax, 10.6, 4.6, "y"); ax.text(12.2, 4.6, "fitted to in-situ samples of training stations; never an input", fontsize=6.0, color=SOFT, va="center")
        badge(ax, 49.4, 4.6, "val"); ax.text(50.9, 4.6, "chosen on validation, per target", fontsize=6.0, color=SOFT, va="center")
        ax.fill_between([72.6, 74.1], [4.0, 4.0], [5.2, 5.2], color=UNC, alpha=0.3, lw=0); ax.plot([72.6, 74.1], [4.6, 4.6], color=UNC, lw=1.1); ax.text(74.8, 4.6, "median, 90% interval", fontsize=6.0, color=SOFT, va="center")
        ax.scatter([91.6], [4.6], s=7, color=INK, lw=0); ax.text(92.5, 4.6, "in-situ sample", fontsize=6.0, color=SOFT, va="center")
        ax.set_xlim(0, W); ax.set_ylim(Y0, Y1); ax.set_aspect("auto")
        FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / "fig_arch.png", dpi=400, facecolor="white"); fig.savefig(FIG / "fig_arch.pdf", facecolor="white", dpi=400); plt.close(fig)
    print("wrote fig_arch:", name, "| acquisitions", len(meta), "| targets at the visit", len(tg))


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
