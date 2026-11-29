"""CK8d: figures built from the model's stored internals and the image chips of real stations. Fits nothing.

Inputs: results/spatial_w30/dump_acq.csv, dump_vis.csv, retrieval_fold{f}.joblib (ab1_ablation.py --dump),
        data/chips/{station}.npz (fm1_fetch_chips.py), data/pairs_w90.csv, stored test predictions.
fig0_record   the model on the record of the held-out lake station with the median turbidity error (same rule as the teaser)
fig9_scatter  retrieval against in-situ value: between station means and within stations (turbidity, chlorophyll-a)
fig_arch      the framework, with that station's image chips, spectrum, retrievals, levels and predictive distributions
fig11_frames  image sequence of a turbid lake, per-pixel retrievals of single acquisitions, and their fusion
fig12_cases   image chips of the stations with the lowest and the highest turbidity error
Each figure is written only when its inputs exist. Text fragments with the numbers quoted in the paper go to paper/gen/.
Usage: MTSPECT_OUT=.../ext python ck8d_real_figs.py
"""
from __future__ import annotations
import os
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.ndimage import median_filter
from scipy.stats import norm, spearmanr
import ck8b_examples as B

OUT, RD, FIG = B.OUT, B.RD, B.FIG
GEN = Path(__file__).resolve().parents[1] / "paper/gen"
BLUE, ORANGE, AQUA, YELLOW, INK, MUTED, GRID = B.BLUE, B.ORANGE, B.AQUA, B.YELLOW, B.INK, B.MUTED, B.GRID
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
WL = [443, 490, 560, 665, 705, 740, 783, 842, 865, 945, 1610, 2190]
TN, SHORT = B.TN, B.SHORT
LAND = ["land_B03", "land_B04", "land_B08", "land_B11", "land_frac"]


def chips(sid):
    f = OUT / f"data/chips/{sid}.npz"
    if not f.exists():
        return None
    d = np.load(f); refl = np.clip((d["x"].astype(np.float32) - 1000) / 10000, 0, None)
    return pd.DataFrame({"item_id": d["item"], "date": pd.to_datetime([i.split("_")[2][:8] for i in d["item"]])}), refl, d["scl"]


def rgb(refl):
    return np.clip(np.moveaxis(refl[[3, 2, 1]], 0, -1) / 0.16, 0, 1) ** 0.8


def clear_order(meta, scl):
    """Acquisitions ordered from clearest: share of water, vegetation and bare-soil pixels in the chip."""
    return np.argsort(-np.isin(scl, [4, 5, 6]).mean((1, 2)))


def dumps():
    if not (RD / "dump_acq.csv").exists():
        return None, None
    a = pd.read_csv(RD / "dump_acq.csv", parse_dates=["acq_time"]); v = pd.read_csv(RD / "dump_vis.csv")
    vis = pd.read_csv(OUT / "data/insitu_visits.csv", usecols=["visit_id", "sample_time"], parse_dates=["sample_time"])
    return a, v.merge(vis, on="visit_id")


def fig_record(a, v, sid, name):
    t = "turbidity"; ga = a[(a.station_id == sid) & (a.target == t)].sort_values("acq_time"); gv = v[(v.station_id == sid) & (v.target == t)].sort_values("sample_time")
    size = 8 + 60 * ga.w / ga.w.max(); row = gv.iloc[0]
    with plt.rc_context({"font.size": 10.5}):
        fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), gridspec_kw={"wspace": 0.34})
        lim = np.exp([min(ga.r.quantile(0.01), gv.y.min(), (gv["mean"] - 1.645 * gv.sd).min()) - 0.2, max(ga.r.quantile(0.99), gv.y.max(), (gv["mean"] + 1.645 * gv.sd).max()) + 0.2])
        for i, (ax, h) in enumerate(zip(axes, ["(1) Retrieval per acquisition", "(2) Site level", "(3) Change over time", "(4) Predictive distribution"])):
            ax.set_title(h, fontsize=10.5, loc="left"); ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[7])); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y")); ax.tick_params(labelsize=8.5)
            ax.set_xlim(ga.acq_time.min() - pd.Timedelta(days=15), ga.acq_time.max() + pd.Timedelta(days=15))
            if i != 2:
                ax.set_yscale("log"); ax.set_ylim(*lim)
        axes[0].scatter(ga.acq_time, np.exp(ga.r), s=size, color=BLUE, alpha=0.7, lw=0); axes[0].set_ylabel("turbidity (FNU)")
        axes[0].text(0.03, 0.04, f"{len(ga)} acquisitions;\nmarker size = precision", transform=axes[0].transAxes, fontsize=8.5, color=MUTED)
        axes[1].scatter(ga.acq_time, np.exp(ga.r), s=size, color=BLUE, alpha=0.2, lw=0)
        axes[1].axhline(np.exp(row.level), color=BLUE, lw=2, label=f"level ({row.estimator}): {np.exp(row.level):.2f}")
        axes[1].axhline(np.exp(row.level_xt), color=ORANGE, lw=2, label=f"cross-target level: {np.exp(row.level_xt):.2f}"); axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
        fac = np.exp(row.lam * gv.anom); axes[2].axhline(1, color=MUTED, lw=0.8, ls=(0, (4, 3))); axes[2].vlines(gv.sample_time, 1, fac, color=AQUA, lw=1.6); axes[2].scatter(gv.sample_time, fac, color=AQUA, s=22, zorder=3)
        axes[2].set_ylabel("factor on the level", labelpad=1); axes[2].text(0.5, 0.04, f"weight $\\lambda$ = {row.lam:g}", transform=axes[2].transAxes, fontsize=8.5, color=MUTED)
        m = np.exp(gv["mean"]); axes[3].errorbar(gv.sample_time, m, yerr=[m - np.exp(gv["mean"] - 1.645 * gv.sd), np.exp(gv["mean"] + 1.645 * gv.sd) - m], fmt="o", ms=4.5, color=ORANGE, elinewidth=1.1, label="prediction, 90%")
        axes[3].scatter(gv.sample_time, np.exp(gv.y), marker="D", s=24, color=INK, zorder=4, label="in situ"); axes[3].legend(frameon=False, fontsize=8.5, loc="lower center", ncol=2, columnspacing=0.8, handletextpad=0.2)
        fig.suptitle(f"{name} (lake), held out", fontsize=10.5, x=0.125, ha="left", y=1.02); B.save(fig, "fig0_record")


def fig_scatter(a, v):
    pr = pd.read_csv(OUT / "data/pairs_w30.csv", usecols=["visit_id", "station_id", "item_id", "dt_days"]); pr = pr[pr.dt_days.abs() <= 2]
    fig, axes = plt.subplots(2, 2, figsize=(6, 5.6)); fig.subplots_adjust(hspace=0.42, wspace=0.36)
    for i, t in enumerate(["turbidity", "chl_a"]):
        d = pr.merge(a[a.target == t][["station_id", "item_id", "r"]], on=["station_id", "item_id"]).groupby(["visit_id", "station_id"]).r.mean().reset_index().merge(v[v.target == t][["visit_id", "y"]], on="visit_id")
        d = d[d.groupby("station_id").y.transform("size") >= 5]; m = d.groupby("station_id")[["y", "r"]].mean(); d["ya"], d["ra"] = d.y - d.groupby("station_id").y.transform("mean"), d.r - d.groupby("station_id").r.transform("mean")
        ax = axes[i, 0]; lim = np.exp([min(m.y.min(), m.r.min()), max(m.y.max(), m.r.max())]); ax.plot(lim, lim, color=MUTED, lw=1, ls=(0, (4, 3))); ax.scatter(np.exp(m.y), np.exp(m.r), s=10, color=BLUE, alpha=0.6, lw=0)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"{TN[t][0]}: station means", fontsize=10, loc="left"); ax.text(0.96, 0.05, f"r = {np.corrcoef(m.y, m.r)[0, 1]:.2f}\n{len(m)} stations", transform=ax.transAxes, ha="right", fontsize=9, color=MUTED)
        ax.set_ylabel(f"retrieval ({TN[t][1]})"); ax.tick_params(labelsize=8.5)
        ax = axes[i, 1]; ax.axhline(0, color=GRID, lw=0.8); ax.scatter(d.ya, d.ra, s=6, color=ORANGE, alpha=0.4, lw=0); ax.set_xlim(-2.5, 2.5); ax.set_ylim(-2.5, 2.5); ax.plot([-2.5, 2.5], [-2.5, 2.5], color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.set_title(f"{TN[t][0]}: within stations", fontsize=10, loc="left"); ax.text(0.96, 0.05, f"r = {np.corrcoef(d.ya, d.ra)[0, 1]:.2f}\n{len(d)} visits", transform=ax.transAxes, ha="right", fontsize=9, color=MUTED); ax.tick_params(labelsize=8.5)
        if i == 1:
            axes[i, 0].set_xlabel("in-situ station mean"); axes[i, 1].set_xlabel("in-situ deviation from station mean (log)")
    B.save(fig, "fig9_scatter")


def card(fig, x, y, w, h, title, colour):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.008", transform=fig.transFigure, fc="none", ec="#b7b5ae", lw=0.9, zorder=0))
    fig.patches.append(FancyBboxPatch((x, y + h - 0.012), w, 0.012, boxstyle="round,pad=0.002,rounding_size=0.006", transform=fig.transFigure, fc=colour, ec=colour, lw=0, zorder=1))
    fig.text(x + 0.008, y + h - 0.03, title, fontsize=10, fontweight="bold", color=INK, va="top", ha="left")


def arrow(fig, x0, y0, x1, y1):
    fig.patches.append(FancyArrowPatch((x0, y0), (x1, y1), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=14, lw=1.5, color="#6f6d68", zorder=5))


def fig_arch(a, v, sid, name):
    c = chips(sid)
    if c is None:
        return
    meta, refl, scl = c; order = clear_order(meta, scl)
    pw = pd.read_csv(OUT / "data/pairs_w90.csv").drop_duplicates(["station_id", "item_id"]); pw = pw[pw.station_id == sid].set_index("item_id")
    summer = [i for i in order if meta.date[i].month in (6, 7, 8)][:3]; poor = [i for i in order[::-1] if (scl[i] == 6).any()][:1]; winter = [i for i in order if meta.date[i].month in (1, 2, 3)][:1]; autumn = [i for i in order if meta.date[i].month in (9, 10)][:1]
    show = sorted(set(summer + autumn + winter + poor), key=lambda i: meta.date[i])[:6]; ex = summer[0]
    t = "turbidity"; ga = a[(a.station_id == sid) & (a.target == t)].sort_values("acq_time"); gv = v[v.station_id == sid]; gt = gv[gv.target == t].sort_values("sample_time")
    with plt.rc_context({"font.size": 9, "axes.grid": False}):
        fig = plt.figure(figsize=(12, 6.3)); y0, h = 0.13, 0.83
        xs = [0.008, 0.196, 0.384, 0.572, 0.79]; ws = [0.172, 0.172, 0.172, 0.202, 0.202]
        titles = ["1  Image record", "2  Descriptors", "3  Retrieval, precision", "4  Two-level fusion", "5  Predictions"]
        for x, w, ti, col in zip(xs, ws, titles, [BLUE, BLUE, AQUA, ORANGE, YELLOW]):
            card(fig, x, y0, w, h, ti, col)
        for i in range(4):
            arrow(fig, xs[i] + ws[i] + 0.002, y0 + h / 2, xs[i + 1] - 0.002, y0 + h / 2)
        # 1: image chips
        for k, i in enumerate(show):
            ax = fig.add_axes([xs[0] + 0.01 + (k % 2) * 0.079, y0 + 0.6 - (k // 2) * 0.245, 0.073, 0.073 * 12 / 6.3 * 1.0]); ax.imshow(rgb(refl[i])); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(meta.date[i].strftime("%d %b %Y"), fontsize=8, pad=2); ax.plot(56, 56, marker="+", color="red", ms=6, mew=1.2)
        fig.text(xs[0] + ws[0] / 2, y0 + 0.012, f"{len(meta)} acquisitions, all kept\n(2.24 km chips; + station)", fontsize=8.5, ha="center", color=MUTED)
        # 2: descriptors of one acquisition
        ax = fig.add_axes([xs[1] + 0.03, y0 + 0.47, 0.112, 0.112 * 12 / 6.3]); win = slice(56 - 8, 56 + 8); ax.imshow(rgb(refl[ex][:, win, win])); wm = scl[ex][win, win] == 6
        ax.contour(wm.astype(float), levels=[0.5], colors=["#00e5ff"], linewidths=1.2); yy, xx = np.nonzero(wm); near = np.argsort((yy - 8) ** 2 + (xx - 8) ** 2)[:9]; ax.scatter(xx[near], yy[near], s=9, color="red", lw=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"320 m window, {meta.date[ex].strftime('%d %b %Y')}", fontsize=8, pad=2)
        fig.text(xs[1] + ws[1] / 2, y0 + 0.455, "water mask (cyan),\n9 pixels used (red)", fontsize=7.6, va="top", ha="center", color=MUTED)
        ax = fig.add_axes([xs[1] + 0.045, y0 + 0.215, 0.115, 0.15]); it = meta.item_id[ex]
        if it in pw.index:
            ax.plot(WL[:9], [pw.loc[it, f"r_{b}"] for b in BANDS[:9]], marker="o", ms=3, color=BLUE, lw=1.3)
        ax.set_xlabel("wavelength (nm)", fontsize=8); ax.set_ylabel("reflectance", fontsize=8); ax.tick_params(labelsize=7.5); ax.spines[["top", "right"]].set_visible(False); ax.set_title("water spectrum $x_j$", fontsize=8.5, pad=2)
        if it in pw.index:
            r = pw.loc[it]; fig.text(xs[1] + 0.012, y0 + 0.02, f"quality $q_j$: {int(r.n_water)} water px,\n   cloud {100 * r.frac_cloud:.0f}%, snow {100 * r.frac_snow:.0f}%,\n   cos sun {r.cos_sza:.2f}\nbank $b_j$: land share {100 * r.land_frac:.0f}%", fontsize=8, color=INK, va="bottom", linespacing=1.4)
        # 3: retrievals over time
        ax = fig.add_axes([xs[2] + 0.042, y0 + 0.42, 0.12, 0.3]); ax.scatter(ga.acq_time, np.exp(ga.r), s=6 + 40 * ga.w / ga.w.max(), color=BLUE, alpha=0.7, lw=0); ax.set_yscale("log")
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator()); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y")); ax.tick_params(labelsize=7.5); ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel("turbidity (FNU)", fontsize=8, labelpad=1); ax.set_title("$r_{jk}$, size = $w_{jk}$", fontsize=8.5, pad=2)
        tk = [x for x in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if ax.get_ylim()[0] <= x <= ax.get_ylim()[1]]; ax.set_yticks(tk); ax.set_yticklabels([f"{x:g}" for x in tk]); ax.minorticks_off()
        fig.text(xs[2] + 0.012, y0 + 0.02, "boosting $f_k$ per target,\ncross-fitted over blocks:\n   $r_{jk}=f_k(x_j,q_j,b_j)$\nprecision from quality\nand season:\n   $w_{jk}=\\exp(-\\hat v_{jk})$", fontsize=8, color=INK, va="bottom", linespacing=1.5)
        # 4: levels and change
        sl = v.groupby(["target", "station_id"]).level_mean.first().unstack(0); zs = ((sl.loc[sid] - sl.mean()) / sl.std()).reindex(list(TN))
        ax = fig.add_axes([xs[3] + 0.045, y0 + 0.5, 0.147, 0.2]); ax.bar(range(7), zs.values, color=[ORANGE if k == t else "#b9c7d8" for k in TN], width=0.7); ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xticks(range(7)); ax.set_xticklabels([SHORT[k] for k in TN], fontsize=7, rotation=45); ax.tick_params(labelsize=7.5); ax.spines[["top", "right"]].set_visible(False); ax.set_ylabel("site level (z)", fontsize=8, labelpad=1)
        ax.set_title("Level 1: site levels, 7 targets", fontsize=8.5, pad=7)
        row = gt.iloc[0]; fig.text(xs[3] + 0.012, y0 + 0.335, f"$L_k=\\sum_j w_{{jk}}r_{{jk}}/\\sum_j w_{{jk}}$  =  {np.exp(row.level):.2f} FNU\n$\\tilde L_k=\\beta_{{k0}}+\\beta_k^\\top(\\bar r_1,\\ldots,\\bar r_7)$  =  {np.exp(row.level_xt):.2f} FNU", fontsize=7.8, va="bottom", linespacing=1.6)
        ax = fig.add_axes([xs[3] + 0.045, y0 + 0.11, 0.147, 0.15]); fac = np.exp(row.lam * gt.anom); ax.axhline(1, color=MUTED, lw=0.7, ls=(0, (4, 3))); ax.vlines(gt.sample_time, 1, fac, color=AQUA, lw=1.4); ax.scatter(gt.sample_time, fac, color=AQUA, s=12, zorder=3)
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator()); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y")); ax.tick_params(labelsize=7.5); ax.spines[["top", "right"]].set_visible(False); ax.set_ylabel("factor", fontsize=8)
        ax.set_title("Level 2: change over time $\\lambda_k\\hat A_k$", fontsize=8.5, pad=2)
        fig.text(xs[3] + 0.012, y0 + 0.015, "target: $y-$ station mean; inputs: season,\nrecent retrievals minus level", fontsize=7.4, color=MUTED, va="bottom")
        # 5: predictive distributions on one sampling date
        day = gv.groupby("visit_id").size().idxmax(); gd = gv[gv.visit_id == day].set_index("target"); when = gd.sample_time.iloc[0]
        for k, tt in enumerate([x for x in TN if x in gd.index]):
            r = gd.loc[tt]; ax = fig.add_axes([xs[4] + 0.01, y0 + 0.68 - k * 0.1, 0.06, 0.07]); z = np.linspace(-3, 3, 120); ax.fill_between(z, norm.pdf(z), color=YELLOW, alpha=0.45, lw=0); ax.plot(z, norm.pdf(z), color="#b07a00", lw=1)
            ax.axvline((r.y - r["mean"]) / r.sd, color=INK, lw=1.3); ax.set_xlim(-3, 3); ax.axis("off")
            g3 = lambda x: f"{x:.0f}" if x >= 100 else f"{x:.2g}"
            fig.text(xs[4] + 0.075, y0 + 0.715 - k * 0.1, f"{TN[tt][0]}\n{g3(np.exp(r['mean']))} [{g3(np.exp(r['mean'] - 1.645 * r.sd))}, {g3(np.exp(r['mean'] + 1.645 * r.sd))}] {TN[tt][1]}", fontsize=7.4, va="center", linespacing=1.35)
        fig.text(xs[4] + ws[4] / 2, y0 + 0.012, f"sampling date {when.strftime('%d %b %Y')}:\nmedian [90% interval]; black line:\nin-situ value (not an input)", fontsize=7.4, ha="center", color=MUTED)
        fig.text(0.5, 0.04, "Validation fold selects, per target: level estimator (mean / precision-weighted / median), use of the cross-target level, and the weight $\\lambda_k\\in\\{0,\\,0.5,\\,1\\}$.\n"
                 "$\\mu_k=\\tilde L_k+\\lambda_k\\hat A_k$,   $y_k\\sim\\mathcal{N}(\\mu_k,\\sigma_k^2)$ with cross-fitted $\\sigma_k$.     In-situ samples are training labels only.", fontsize=8, ha="center", color=INK, linespacing=1.5)
        fig.text(0.5, 0.008, f"Example: station {name}, withheld from training together with all stations within 20 km.", fontsize=8.3, ha="center", color=MUTED)
        FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / "fig_arch.png", dpi=300, facecolor="white"); fig.savefig(FIG / "fig_arch.pdf", facecolor="white", dpi=300); plt.close(fig); print("wrote fig_arch")


def fig_frames(a, sid, name, fold):
    c = chips(sid); mf = RD / f"retrieval_fold{fold}.joblib"
    if c is None or not mf.exists() or a is None:
        return  # the precisions come from the model dump
    meta, refl, scl = c; M = joblib.load(mf)["turbidity"]; cols = M["cols"]
    pw = pd.read_csv(OUT / "data/pairs_w90.csv").drop_duplicates(["station_id", "item_id"]); pw = pw[pw.station_id == sid].set_index("item_id")
    pw["q_logn"] = np.log1p(pw.n_water); pw["q_spread"] = np.log(pw.spread_b04.clip(lower=1e-4))
    w = a[(a.station_id == sid) & (a.target == "turbidity")].set_index("item_id").w if a is not None else pd.Series(dtype=float)
    win = slice(56 - 40, 56 + 40); maps, wts, keep = [], [], []
    for i, it in enumerate(meta.item_id):
        if it not in pw.index:
            continue
        water = scl[i][win, win] == 6
        if water.sum() < 50:
            continue
        spec = np.log(np.clip(np.stack([median_filter(refl[i, b][win, win], 3) for b in range(12)]), 1e-3, None))  # 3 x 3 median, as the 9-pixel median of a station
        X = pd.DataFrame({f"r_{b}": spec[k][water] for k, b in enumerate(BANDS)})
        for cname in cols:
            if cname not in X:
                X[cname] = pw.loc[it, cname]
        m = np.full(water.shape, np.nan); m[water] = M["model"].predict(X[cols]) * M["sd"] + M["mu"]; maps.append(m); wts.append(w.get(it, 1.0)); keep.append(i)
    maps, wts = np.array(maps), np.array(wts); ww = np.where(np.isnan(maps), 0, wts[:, None, None]); fused = np.nansum(np.nan_to_num(maps) * ww, 0) / np.maximum(ww.sum(0), 1e-12); nobs = (~np.isnan(maps)).sum(0)
    fused[nobs < 5] = np.nan; spread = np.nanstd(maps, 0); spread[nobs < 5] = np.nan
    order = [k for k in np.argsort(-np.isin(scl[keep][:, win, win], [4, 5, 6]).mean((1, 2))) if meta.date[keep[k]].month in (5, 6, 7, 8, 9)]
    sel = sorted(order[:3], key=lambda k: meta.date[keep[k]]); low = int(np.argmin(np.where(np.array([(scl[i][win, win] == 6).sum() for i in keep]) > 200, wts, np.inf))); sel = sel + [low]
    vmin, vmax = np.exp(np.nanpercentile(fused, [2, 98])) * [0.5, 2.0]; nrm = matplotlib.colors.LogNorm(vmin, vmax)
    with plt.rc_context({"font.size": 9.5, "axes.grid": False}):
        fig = plt.figure(figsize=(12, 5.0)); gs = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, 1, 0.07, 0.42, 1.15], hspace=0.16, wspace=0.08)
        for j, k in enumerate(sel):
            i = keep[k]; ax = fig.add_subplot(gs[0, j]); ax.imshow(rgb(refl[i][:, win, win])); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(meta.date[i].strftime("%d %b %Y"), fontsize=10)
            if j == 0:
                ax.set_ylabel("Sentinel-2 true colour", fontsize=10)
            ax = fig.add_subplot(gs[1, j]); ax.imshow(np.full(maps[k].shape + (3,), 0.86)); im = ax.imshow(np.exp(maps[k]), cmap="turbo", norm=nrm); ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel(f"relative precision {wts[k] / wts.max():.2f}", fontsize=9.5)
            if j == 0:
                ax.set_ylabel("single-acquisition retrieval", fontsize=10)
        cax = fig.add_subplot(gs[1, 4]); cb = fig.colorbar(im, cax=cax); cb.set_label("turbidity (FNU)", fontsize=9.5); tk = [t for t in (0.5, 1, 2, 5, 10, 20, 50, 100, 200) if vmin <= t <= vmax]; cb.set_ticks(tk); cb.set_ticklabels([f"{t:g}" for t in tk]); cb.ax.minorticks_off(); cb.ax.tick_params(labelsize=8.5)
        ax = fig.add_subplot(gs[0, 6]); ax.imshow(np.full(fused.shape + (3,), 0.86)); ax.imshow(np.exp(fused), cmap="turbo", norm=nrm); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"SLATE level, {len(maps)} acquisitions", fontsize=10)
        ax = fig.add_subplot(gs[1, 6]); ax.imshow(np.full(fused.shape + (3,), 0.86)); im2 = ax.imshow(spread, cmap="viridis", vmin=0, vmax=np.nanpercentile(spread, 98)); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("spread between acquisitions (log)", fontsize=10); cb = fig.colorbar(im2, ax=fig.axes[-2:], fraction=0.046, pad=0.03, shrink=0.46, anchor=(0, 0)); cb.ax.tick_params(labelsize=8.5)
        B.save(fig, "fig11_frames")
    obs = B.load(); o = obs[(obs.model == B.P) & (obs.target == "turbidity") & (obs.station_id == sid)]
    c9 = np.exp(np.nanmedian(fused[36:45, 36:45])); single = np.array([np.exp(np.nanmedian(m[36:45, 36:45])) for m in maps if not np.isnan(m[36:45, 36:45]).all()])
    (GEN / "caption_frames.tex").write_text("\\gdef\\capframes{" + f"From image sequence to site estimate at the lake station {name}, withheld from training. Top: Sentinel-2 true-colour chips (1.6\\,km) of three clear summer acquisitions and of the usable acquisition with the lowest learned precision. Bottom: turbidity retrieved from each acquisition alone, with its precision relative to the best acquisition of the station. Right: the precision-weighted fusion of all {len(maps)} acquisitions and the spread between acquisitions. Land and pixels with fewer than five water observations are grey." + "}", encoding="utf-8")
    (GEN / "text_frames.tex").write_text(f"Fig.~\\ref{{fig:frames}} follows the model through the images of one station: {name}, the lake station with the highest mean turbidity among lake stations with at least twelve test visits and an open-water window. For this illustration the retrieval is applied to every water pixel of the chip, each pixel being treated as a station (median of its $3\\times3$ neighbourhood, with the acquisition's quality and bank descriptors). Retrievals from single acquisitions differ between dates and are noisy within the lake: at the station, single-acquisition values range from {np.percentile(single, 5):.1f} to {np.percentile(single, 95):.1f}\\,FNU (5th to 95th percentile over {len(single)} acquisitions). The fourth column shows the usable acquisition to which the precision model gives the lowest weight. The fused level is spatially coherent and gives {c9:.1f}\\,FNU at the station, against an in-situ mean of {np.exp(o.y.mean()):.1f}\\,FNU over {len(o)} visits that the model did not see.", encoding="utf-8")
    print("frames:", name, "station value", round(c9, 2), "in situ", round(float(np.exp(o.y.mean())), 2))


def fig_cases():
    e = pd.read_csv(RD / "station_errors.csv"); e = e[e.target == "turbidity"].sort_values("ae"); have = [s for s in e.station_id if (OUT / f"data/chips/{s}.npz").exists()]
    if len(have) < 0.98 * len(e):
        return  # wait for all chips, so that the best and the worst stations are the true ones
    e = e[e.station_id.isin(have)]; sel = pd.concat([e.head(4), e.tail(4)]); pw = pd.read_csv(OUT / "data/pairs_w90.csv", usecols=["station_id", "item_id", "n_water"]).drop_duplicates(["station_id", "item_id"]).groupby("station_id").n_water.median()
    with plt.rc_context({"font.size": 9.5, "axes.grid": False}):
        fig, axes = plt.subplots(2, 4, figsize=(12, 6.3)); fig.subplots_adjust(hspace=0.22, wspace=0.05)
        for ax, (_, r) in zip(axes.ravel(), sel.iterrows()):
            meta, refl, scl = chips(r.station_id); win = slice(56 - 40, 56 + 40); cl = np.isin(scl, [4, 5, 6]).mean((1, 2)); ks = [k for k in range(len(meta)) if meta.date[k].month in (6, 7, 8) and cl[k] >= 0.9 * cl.max()] or list(range(len(meta)))
            ks = [k for k in ks if (refl[k, 1] == 0).mean() < 0.002] or ks; i = min(ks, key=lambda k: refl[k, 1].mean())  # scene classification misses thin cloud: take the lowest blue reflectance among scenes without saturated-dark pixels
            ax.imshow(rgb(refl[i][:, win, win])); ax.plot(40, 40, marker="+", color="red", ms=10, mew=1.6); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{' '.join(str(r['name']).split())} ({str(r.kind).lower()})", fontsize=9.5); ax.set_xlabel(f"error factor {np.exp(r.ae):.1f}; {pw.get(r.station_id, 0):.0f} water px", fontsize=9.5)
        axes[0, 0].set_ylabel("lowest error", fontsize=10.5); axes[1, 0].set_ylabel("highest error", fontsize=10.5); B.save(fig, "fig12_cases")
    e = e.join(pw, on="station_id"); lo, hi = e.head(len(e) // 5), e.tail(len(e) // 5)
    (GEN / "caption_cases.tex").write_text("\\gdef\\capcases{" + "Sentinel-2 true-colour chips (1.6\\,km, clear summer acquisition) of the four held-out stations with the lowest (top) and the highest (bottom) mean absolute turbidity error on spatial blocks, among stations with at least six test visits. The cross marks the station. Error factor: exponential of the mean absolute log error." + "}", encoding="utf-8")
    (GEN / "text_cases.tex").write_text(f"Fig.~\\ref{{fig:cases}} shows the stations at the two ends of the error distribution for turbidity. Narrow channels, where the 320\\,m window holds few water pixels, are over-represented among the highest errors. Over all stations, the fifth with the lowest error has a median of {lo.n_water.median():.0f} water pixels in the window and is {100 * (lo.kind == 'Lake').mean():.0f}\\% lakes; the fifth with the highest error has {hi.n_water.median():.0f} water pixels and is {100 * (hi.kind == 'Lake').mean():.0f}\\% lakes.", encoding="utf-8")
    print("cases written")


def main():
    a, v = dumps(); d = B.load(); names = d.drop_duplicates("station_id").set_index("station_id").name; folds = pd.read_csv(OUT / "data/folds.csv").set_index("station_id").fold_spatial
    sid = B.pick(d, "turbidity", "Lake")
    if a is not None:
        fig_record(a, v, sid, names[sid]); fig_scatter(a, v); fig_arch(a, v, sid, names[sid])
    p = d[(d.model == B.P) & (d.target == "turbidity") & (d.EnvironmentType == "Lake")]; g = p.groupby("station_id").y.agg(["size", "mean"])
    nw = pd.read_csv(OUT / "data/pairs_w90.csv", usecols=["station_id", "item_id", "n_water"]).drop_duplicates(["station_id", "item_id"]).groupby("station_id").n_water.median()
    g = g[(g["size"] >= 12) & (nw.reindex(g.index) >= 150)]; tur = g["mean"].idxmax()
    fig_frames(a, tur, names[tur], folds[tur]); fig_cases()


if __name__ == "__main__":
    main()
