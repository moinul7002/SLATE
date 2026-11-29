"""CK8b: teaser and data overview (scope S1 in FIXES.md). Fits nothing.

fig5_teaser    in-situ and predicted station levels on the map of Finland (SLATE, spatial blocks, stations held out), and
               the record of the held-out lake station with the median error (rule-based choice)
fig8_data      stations by type, sampling through the year, target distributions, correlation between targets
Usage: MTSPECT_OUT=.../ext python ck8b_examples.py
"""
from __future__ import annotations
import os
from pathlib import Path
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(os.environ.get("MTSPECT_OUT", Path(__file__).resolve().parents[1] / "ext"))
RD, FIG = OUT / "results/spatial_w30", OUT / "results/figures"
P = "T7_twolevel_auto"
BLUE, ORANGE, AQUA, YELLOW, INK, MUTED, GRID = "#3d5a99", "#c8553d", "#1f8a8a", "#b8862b", "#1b2a41", "#5c677d", "#e4e3df"  # palette of ck8e_framework.py
TN = {"turbidity": ("Turbidity", "FNU"), "tss": ("Suspended solids", "mg/l"), "colour": ("Colour", "mg Pt/l"), "chl_a": ("Chlorophyll-a", "µg/l"),
      "tn": ("Total nitrogen", "µg/l"), "tp": ("Total phosphorus", "µg/l"), "conductivity": ("Conductivity", "mS/m")}
SHORT = {"turbidity": "Turb.", "tss": "TSS", "colour": "Colour", "chl_a": "Chl-a", "tn": "TN", "tp": "TP", "conductivity": "Cond."}
MIN_VISITS = 12
plt.rcParams.update({"font.family": "Arial", "font.size": 10.5, "pdf.fonttype": 42, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
FIN = gpd.read_file(OUT / "data/aux_ne/finland.geojson"); NEI = gpd.read_file(OUT / "data/aux_ne/neighbours.geojson")  # Natural Earth, public domain


def basemap(ax, labels=True):
    NEI.plot(ax=ax, color="#f1f0ec", edgecolor="#cfcdc6", linewidth=0.5); FIN.plot(ax=ax, color="white", edgecolor="#6f6d68", linewidth=0.9)
    ax.set_xlim(19.2, 32.2); ax.set_ylim(59.4, 70.4); ax.set_aspect(1 / np.cos(np.deg2rad(65))); ax.grid(False); ax.set_facecolor("#dfeaf3")
    ax.set_xticks([20, 25, 30]); ax.set_xticklabels(["20°E", "25°E", "30°E"], fontsize=9); ax.set_yticks([60, 65, 70]); ax.set_yticklabels(["60°N", "65°N", "70°N"] if labels else [], fontsize=9)


def load():
    tw = pd.read_csv(RD / "predictions_twolevel.csv"); tw = tw[tw.model == P]
    d = tw.groupby(["model", "visit_id", "target"])[["y", "mean", "sd"]].mean().reset_index()  # seed average
    v = pd.read_csv(OUT / "data/insitu_visits.csv", usecols=["visit_id", "station_id", "sample_time", "lon", "lat", "name", "EnvironmentType"], parse_dates=["sample_time"])
    return d.merge(v, on="visit_id")


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white"); plt.close(fig); print("wrote", name)


def record(ax, g, unit, legend=False):
    g = g.sort_values("sample_time"); m = np.exp(g["mean"]); lo, hi = np.exp(g["mean"] - 1.645 * g["sd"]), np.exp(g["mean"] + 1.645 * g["sd"])
    ax.errorbar(g.sample_time, m, yerr=[m - lo, hi - m], fmt="o", ms=4.5, color=ORANGE, ecolor=ORANGE, elinewidth=1.1, alpha=0.9, label="SLATE, 90% interval")
    ax.scatter(g.sample_time, np.exp(g.y), marker="D", s=24, color=INK, zorder=4, label="in situ")
    ax.set_yscale("log"); ax.set_ylabel(unit); ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y")); ax.tick_params(labelsize=9)
    if legend:
        ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))


def pick(d, t, kind):
    """The station of this kind (Lake / River) with the median mean absolute error among those with enough test visits."""
    g = d[(d.model == P) & (d.target == t) & (d.EnvironmentType == kind)].assign(ae=lambda x: (x.y - x["mean"]).abs())
    n = g.groupby("station_id").ae.agg(["size", "mean"]); n = n[n["size"] >= MIN_VISITS].sort_values("mean")
    return n.index[(len(n) - 1) // 2]


def main():
    d = load(); p = d[d.model == P]
    st = d.groupby(["model", "target", "station_id"]).agg(n=("y", "size"), obs=("y", "mean"), pred=("mean", "mean"), lon=("lon", "first"), lat=("lat", "first")).reset_index()
    st = st[st.n >= 3]

    # teaser (single column: drawn 6 in wide)
    t = "turbidity"; g = st[(st.model == P) & (st.target == t)]
    fig = plt.figure(figsize=(6, 6.9)); gs = fig.add_gridspec(2, 2, height_ratios=[2.5, 1], hspace=0.24, wspace=0.04)
    nrm = matplotlib.colors.LogNorm(*np.exp(np.percentile(g.obs, [3, 97])))
    for i, (col, title) in enumerate([("obs", "In situ"), ("pred", "SLATE, station held out")]):
        ax = fig.add_subplot(gs[0, i]); basemap(ax, labels=i == 0); sc = ax.scatter(g.lon, g.lat, c=np.exp(g[col]), s=11, cmap="viridis", norm=nrm, lw=0.2, edgecolor="white", zorder=3)
        ax.set_title(title, fontsize=10.5, loc="left")
    cb = fig.colorbar(sc, ax=fig.axes, fraction=0.03, pad=0.02); cb.set_label("station turbidity (FNU)", fontsize=9.5); cb.ax.tick_params(labelsize=9)
    sid = pick(d, t, "Lake"); ax = fig.add_subplot(gs[1, :]); record(ax, p[(p.target == t) & (p.station_id == sid)], "turbidity (FNU)", legend=True)
    ax.set_title(f"Held-out lake station with median error: {p[p.station_id == sid].name.iloc[0]}", fontsize=10.5, loc="left")
    save(fig, "fig5_teaser")

    # data overview (double column)
    v = pd.read_csv(OUT / "data/insitu_visits.csv", parse_dates=["sample_time"]); pr = pd.read_csv(OUT / "data/pairs_w30.csv", usecols=["visit_id", "dt_days"])
    fig = plt.figure(figsize=(12, 5.6)); gs = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.5, 1.25], hspace=0.5, wspace=0.3)
    ax = fig.add_subplot(gs[:, 0]); basemap(ax); s1 = v.drop_duplicates("station_id")
    kinds = [("Lake", BLUE, "lake or pond"), ("River", ORANGE, "river"), ("Stream", AQUA, "stream or ditch"), ("Coast", YELLOW, "coast")]
    for key, colour, lab in kinds:
        m = s1.EnvironmentType.str.startswith(key) | (s1.EnvironmentType.eq("Ditch") if key == "Stream" else False) | (s1.EnvironmentType.str.startswith("Pond") if key == "Lake" else False)
        ax.scatter(s1.lon[m], s1.lat[m], s=9, color=colour, lw=0.2, edgecolor="white", zorder=3, label=f"{lab} ({int(m.sum())})")
    ax.legend(frameon=True, framealpha=0.9, edgecolor=GRID, fontsize=8.5, loc="upper left", borderpad=0.4, handletextpad=0.2); ax.set_title("(a) Stations by type", fontsize=10.5, loc="left")
    ax = fig.add_subplot(gs[0, 1]); mth = v.sample_time.dt.month; lake = v.EnvironmentType.eq("Lake")
    ax.bar(range(1, 13), [(mth[lake] == k).sum() for k in range(1, 13)], color=BLUE, label="lakes"); ax.bar(range(1, 13), [(mth[~lake] == k).sum() for k in range(1, 13)], bottom=[(mth[lake] == k).sum() for k in range(1, 13)], color=ORANGE, label="other waters")
    ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND"), fontsize=9); ax.set_ylabel("visits"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("(b) Sampling visits by month, 2023-2024", fontsize=10.5, loc="left"); ax.grid(axis="x", visible=False)
    ax = fig.add_subplot(gs[1, 1]); near = pr.assign(a=pr.dt_days.abs()).groupby("visit_id").a.min()
    ax.hist(pr.dt_days, bins=np.arange(-30, 31, 2), color="#b9c7d8", label="all acquisitions within 30 d"); ax.hist(pr.dt_days[pr.dt_days.abs().isin(near.reindex(pr.visit_id).values) & (pr.dt_days.abs() == near.reindex(pr.visit_id).values)], bins=np.arange(-30, 31, 2), color=BLUE, label="nearest acquisition of a visit")
    ax.set_xlabel("acquisition time minus sampling time (days)"); ax.set_ylabel("acquisitions"); ax.legend(frameon=False, fontsize=9); ax.set_title("(c) Time offset between acquisition and sampling", fontsize=10.5, loc="left")
    ax = fig.add_subplot(gs[0, 2]); data = [np.log10(v[t].dropna()[v[t].dropna() > 0]) for t in TN]
    vp = ax.violinplot(data, showmedians=True, widths=0.85)
    for b in vp["bodies"]:
        b.set_facecolor(BLUE); b.set_alpha(0.45)
    for k in ["cmedians", "cbars", "cmins", "cmaxes"]:
        vp[k].set_color(MUTED); vp[k].set_linewidth(0.9)
    ax.set_xticks(range(1, 8)); ax.set_xticklabels([SHORT[t] for t in TN], fontsize=8.5, rotation=30); ax.set_ylabel("log$_{10}$ value (unit of Table 1)"); ax.set_title("(d) Distribution of the targets", fontsize=10.5, loc="left")
    ax = fig.add_subplot(gs[1, 2]); C = np.log(v[list(TN)].where(v[list(TN)] > 0)).groupby(v.station_id).mean().corr(min_periods=30).values
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1); ax.set_xticks(range(7)); ax.set_yticks(range(7)); ax.set_xticklabels([SHORT[t] for t in TN], fontsize=8.5, rotation=45); ax.set_yticklabels([SHORT[t] for t in TN], fontsize=8.5); ax.grid(False)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{C[i, j]:.1f}".replace("-0.0", "0.0"), ha="center", va="center", fontsize=7.5, color="white" if abs(C[i, j]) > 0.6 else INK)
    ax.set_title("(e) Correlation of station means (log)", fontsize=10.5, loc="left"); fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=8.5)
    save(fig, "fig8_data")
    pd.DataFrame(C, index=list(TN), columns=list(TN)).round(3).to_csv(OUT / "results/target_correlation.csv")



if __name__ == "__main__":
    main()
