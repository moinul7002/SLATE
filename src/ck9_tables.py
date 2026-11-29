"""CK9: tables and in-text numbers of the manuscript, from the plan R1 scores only (score_plan.py). Fits nothing.

Scope S1 (FIXES.md, 2026-11-29): one method, nine comparison rows, ten ablation rows, five protocols, thirteen scores,
one layout for every table (protocols as blocks of rows). Differences are other minus SLATE: positive = SLATE better.
Writes paper/gen/tab_*.tex, numbers.tex (\\N{key} macros) and claims.txt (what the text says, OK or FAIL on the current
files, then the verdict of every comparison). Usage: python ck9_tables.py [--selftest]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, GEN = ROOT / "ext/results", ROOT / "paper/gen"
PROT = {"spatial": "Spatial blocks", "basin": "River basins", "station": "Station groups", "time": "Time hold-out",
        "new25": "2025, new stations"}  # "y25" (2025, stations seen) is scored but not reported (author, 2026-11-29; FIXES.md)
DATA = {p: "conf" if p == "new25" else "ext" for p in PROT}
HALVES = {"a": ["spatial", "basin", "station"], "b": ["time", "new25"]}
P = "T7_twolevel_auto"
# (model, row label, key in numbers.tex)
SAT = [(P, r"\textbf{SLATE}", "P"), ("GP_fusion", "Gaussian-process fusion", "GP"), ("B_gbm_all_land_stn_img", "Boosting, station-wide", "STN"),
       ("B_gbm_all_land_img", "Boosting, pooled 30 d", "GBM"), ("B_MDN", "Mixture density network", "MDN"),
       ("B_gbm", "Boosting, nearest image", "NEAR"), ("M0_climatology", "Climatology", "CLIM")]
REF = [("REF_idw", r"Interpolation of nearby stations$^{\dagger}$", "IDW"), ("REF_season", r"Season only$^{\dagger}$", "SEAS"),
       ("REF_history_season", r"Station history by season$^{\dagger}$", "HIST")]
ABL = [("T6_twolevel_xt_xcal", r"$-$ retrieval-fit selection", "T6"), ("T5_twolevel_xt", r"$-$ cross-fitted spread", "T5"),
       ("T2_twolevel", r"$-$ cross-target level", "T2"), ("T1_site_weighted", r"$-$ change-over-time term", "T1"),
       ("T0_site_mean", r"$-$ choice of level estimator (mean of retrievals)", "T0"),
       ("A_no_images", "No image features", "noimg"), ("A_nowater", "No water spectrum or image features", "nowater"), ("A_visit30", "Level from 30 d around the visit", "visit30"),
       ("A_season", "Change term from season only", "season"), ("A_absloss", "Absolute-error loss in the retrieval", "absloss")]
ABL_SUPP = [("A_noprec", "Equal weights for all acquisitions", "noprec"), ("A_noland", "No bank reflectance", "noland")]  # supplement only (author, 2026-11-29)
OTHER = [("B_gbm_all_land_xcal_img", "Boosting, pooled 30 d, cross-fitted spread"), ("B_gbm_all_land_xcal_stn_img", "Boosting, station-wide, cross-fitted spread"),
         ("B_rf_all_land_img", "Forest, pooled 30 d"), ("B_rf_all_land_stn_img", "Forest, station-wide"), ("B_rf", "Forest, nearest image"),
         ("B_ngboost", "NGBoost, nearest image"), ("B_ridge", "Ridge, nearest image"), ("REF_history", r"Station history$^{\dagger}$")]
COLS = [("crps", "CRPS", "min"), ("crpss_vs_clim", "CRPSS", "max"), ("rmse_log", "RMSE", "min"), ("mae_log", "MAE", "min"), ("r2", "$R^2$", "max"),
        ("r2_within", r"$R^2_{\mathrm{w}}$", "max"), ("spearman", r"$\rho$", "max"), ("nll", "NLL", "min"), ("cov50", "C50", None), ("cov90", "C90", None),
        ("ece", "ECE", "min"), ("sd_mean", r"$\bar\sigma$", None), ("err_unc_spearman", r"$\rho_{e\sigma}$", None)]
PER_RECORD = {"GP_fusion", "B_MDN"}  # the only rows whose spread differs between records of a target and fold
TNAME = {"turbidity": "Turbidity", "tss": "Suspended solids", "colour": "Colour", "chl_a": "Chlorophyll-a", "tn": "Total nitrogen", "tp": "Total phosphorus", "conductivity": "Conductivity"}
UNIT = {"turbidity": "FNU", "tss": "mg/l", "colour": "mg Pt/l", "chl_a": r"$\mu$g/l", "tn": r"$\mu$g/l", "tp": r"$\mu$g/l", "conductivity": "mS/m"}
S4 = lambda p: ROOT / DATA[p] / "results" / f"s4_site_time_{p}.csv"
num, claims = {}, []


def f3(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}".replace("-", "$-$")


def ci(d, lo, hi, n=3):
    return f"{f3(d, n)} ({f3(lo, n)}, {f3(hi, n)})"


def verdict(lo, hi):
    """Other minus SLATE: 'ahead' = SLATE better and the interval excludes zero, 'behind' = the other model is."""
    return "missing" if pd.isna(lo) else "ahead" if lo > 0 else "behind" if hi < 0 else "ns"


FAMILY = {"pooled boosting": "B_gbm_all_land_img", "GP fusion": "GP_fusion", "MDN": "B_MDN"}


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p))
    out[o] = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]), 1)
    return out


def differences_to_slate():
    """plan_ablation.csv for the reported protocols; the primary family gets its CRPS interval from its 20,000 draws and
    its Holm-adjusted p over the reported tests (NaN elsewhere)."""
    ab = pd.read_csv(RES / "plan_ablation.csv"); ab = ab[ab.protocol.isin(PROT)].set_index(["protocol", "model"]); ab["holm"] = np.nan
    pf = pd.read_csv(RES / "plan_primary.csv")
    assert np.allclose(holm(pf.crps_p), pf.holm_p, atol=1e-4), "holm() does not reproduce score_plan on the full family"
    pf = pf[pf.protocol.isin(PROT)]; pf = pf.assign(holm_p=holm(pf.crps_p))
    for r in pf.itertuples():
        ab.loc[(r.protocol, FAMILY[r.against]), ["crps_lo", "crps_hi", "crps_p", "holm"]] = r.crps_lo, r.crps_hi, r.crps_p, r.holm_p
    return ab


def crps_verdict(r):
    """As verdict; a primary comparison is 'ahead' only if its Holm-adjusted p is below 0.05 as well."""
    v = verdict(r.crps_lo, r.crps_hi)
    return "ns" if v == "ahead" and r.holm >= 0.05 else v


def write(name, lines):
    (GEN / f"{name}.tex").write_text("\n".join(lines))


def blocks(name, ncol, head, body):
    """One tabular per half of the protocols; body(p) gives the rows of protocol p."""
    for half, prots in HALVES.items():
        L = [r"\begin{tabular}{@{}l" + "c" * ncol + r"@{}}", r"\toprule", head + r" \\"]
        for p in prots:
            L += [r"\midrule", rf"\multicolumn{{{ncol + 1}}}{{@{{}}l}}{{\textit{{{PROT[p]}}}}} \\"] + body(p)
        write(f"{name}_{half}", L + [r"\bottomrule", r"\end{tabular}"])


def score_table(name, macro, rows, ranked):
    """Thirteen scores per row and protocol. Best value among the ranked rows in bold (ties at the printed precision)."""
    def body(p):
        L = []
        for m, label, *_ in rows:
            cells = []
            for c, _, how in COLS:
                v = macro.loc[(p, m), c] if (p, m) in macro.index else np.nan
                if (c == "err_unc_spearman" and m not in PER_RECORD) or (c == "spearman" and m == "M0_climatology"):
                    v = np.nan
                col = macro.loc[[(p, r) for r in ranked if (p, r) in macro.index], c]
                best = how and not pd.isna(v) and m in ranked and round(v, 3) == round(col.min() if how == "min" else col.max(), 3)
                cells.append(rf"\textbf{{{f3(v)}}}" if best else f3(v))
            L.append(label + " & " + " & ".join(cells) + r" \\")
        return L
    blocks(name, len(COLS), "Model & " + " & ".join(c[1] for c in COLS), body)


def diff_table(name, ab, rows, holm=None):
    """Paired differences to SLATE. Bold: SLATE better, interval excludes zero. Underlined: the other row better."""
    def cell(r, k):
        s = ci(r[f"d_{k}"], r[f"{k}_lo"], r[f"{k}_hi"])
        return {"ahead": rf"\textbf{{{s}}}", "behind": rf"\underline{{{s}}}"}.get(crps_verdict(r) if k == "crps" else verdict(r[f"{k}_lo"], r[f"{k}_hi"]), s)

    def body(p):
        L = []
        for m, label, *_ in rows:
            if (p, m) not in ab.index:
                continue  # a reference that does not exist under this protocol
            r = ab.loc[(p, m)]
            h = [] if holm is None else [f3(holm[(p, m)]) if (p, m) in holm else "--"]
            L.append(label + " & " + " & ".join([cell(r, "crps"), cell(r, "rmse")] + h) + r" \\")
        return L
    blocks(name, 2 + (holm is not None), r"Compared with SLATE & $\Delta$CRPS (95\% interval) & $\Delta$RMSE (95\% interval)" + (" & Holm $p$" if holm is not None else ""), body)


def selftest():
    assert [verdict(0.1, 0.2), verdict(-0.2, -0.1), verdict(-0.1, 0.1), verdict(np.nan, np.nan)] == ["ahead", "behind", "ns", "missing"]
    assert ci(-0.0521, -0.061, 0.043) == "$-$0.052 ($-$0.061, 0.043)" and f3(np.nan) == "--"
    assert np.allclose(holm([0.03, 0.01, 0.04]), [0.06, 0.03, 0.06])
    print("ck9 selftest ok")


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    rd = lambda n: pd.read_csv(RES / f"plan_{n}.csv").query("protocol in @PROT")  # the reported protocols only
    macro, mt, ab = rd("metrics_macro").set_index(["protocol", "model"]), rd("metrics_target"), differences_to_slate()
    assert set(PROT) == set(macro.index.get_level_values(0)), "score_plan has not scored every reported protocol"
    holm_p = ab.holm.dropna().to_dict(); assert len(holm_p) == 3 * len(PROT)
    sat = [m for m, *_ in SAT]

    score_table("tab_models", macro, SAT + REF, sat)
    diff_table("tab_paired", ab, SAT[1:] + REF, holm_p)
    score_table("tab_abl", macro, [SAT[0]] + ABL, [P] + [m for m, *_ in ABL])
    diff_table("tab_abl_paired", ab, ABL)
    diff_table("tab_supp_abl", ab, ABL_SUPP)
    score_table("tab_supp_models", macro, [SAT[0]] + [(m, l, "") for m, l in OTHER], [P] + [m for m, _ in OTHER if not m.startswith("REF")])

    # SLATE per target
    tcols = [("n", "Records", 0), ("stations", "Stations", 0), ("rmse_log", "RMSE", 3), ("mae_log", "MAE", 3), ("r2", "$R^2$", 3), ("r2_within", r"$R^2_{\mathrm{w}}$ (95\% interval)", 3),
             ("spearman", r"$\rho$", 3), ("mdsa_pct", r"MdSA (\%)", 0), ("bias_pct", r"Bias (\%)", 0), ("crps", "CRPS", 3), ("crpss_vs_clim", "CRPSS", 3), ("nll", "NLL", 3), ("cov90", "C90", 3), ("ece", "ECE", 3)]
    own = mt[mt.model == P].set_index(["protocol", "target"])

    def target_rows(p):
        L = []
        for t in [t for t in TNAME if (p, t) in own.index]:
            r = own.loc[(p, t)]
            cells = [ci(r.r2_within, r.r2_within_lo, r.r2_within_hi) if c == "r2_within" else f3(r[c], d) for c, _, d in tcols]
            L.append(TNAME[t] + " & " + " & ".join(cells) + r" \\")
            num[f"wi.{t}.{p}"] = ci(r.r2_within, r.r2_within_lo, r.r2_within_hi)
            for c, k in (("rmse_log", "rmse"), ("crps", "crps"), ("r2", "r2"), ("cov90", "cov90"), ("crpss_vs_clim", "crpss")):
                num[f"t.{k}.{t}.{p}"] = f3(r[c])
            num[f"t.n.{t}.{p}"] = f"{int(r.n):,}"
            if t == "turbidity":
                claims.append((f"SLATE within-station R2 above zero, turbidity, {p}", bool(r.r2_within_lo > 0)))
        return L
    blocks("tab_target", len(tcols), "Target & " + " & ".join(c[1] for c in tcols), target_rows)

    # supplement: screened acquisitions, station-level and water-type scores of SLATE
    sc = rd("screening").set_index(["protocol", "model"])
    srows = [(P, "SLATE, screened"), ("SLATE, unscreened", "SLATE, all acquisitions"), ("pooled boosting, screened", "Boosting, pooled 30 d, screened"),
             ("pooled boosting, unscreened", "Boosting, pooled 30 d, all acquisitions"), ("GP fusion, screened", "GP fusion, screened"),
             ("GP fusion, unscreened", "GP fusion, all acquisitions"), ("M0_climatology", "Climatology")]

    def screen_rows(p):
        L = []
        for m, label in srows:
            r = sc.loc[(p, m)]
            mark = lambda k: {"ahead": r"\textbf{%s}", "behind": r"\underline{%s}"}.get(verdict(r[f"{k}_lo"], r[f"{k}_hi"]), "%s") % ci(r[f"d_{k}"], r[f"{k}_lo"], r[f"{k}_hi"])
            d = ["--", "--"] if m == P else [mark("crps"), mark("rmse")]
            L.append(label + " & " + " & ".join([f3(r.crps), f3(r.rmse_log), f3(r.r2), f3(r.cov90)] + d) + r" \\")
        num[f"scr.share.{p}"] = f"{100 * sc.loc[(p, P), 'share_of_records']:.0f}"
        return L
    blocks("tab_supp_screen", 6, r"Model & CRPS & RMSE & $R^2$ & C90 & $\Delta$CRPS (95\% interval) & $\Delta$RMSE (95\% interval)", screen_rows)

    site = rd("site"); site = site[site.model == P].set_index(["protocol", "target"])
    ty = rd("type"); ty = ty[ty.model == P].set_index(["protocol", "target", "type"])

    def site_rows(p):
        L = []
        for t in [t for t in TNAME if (p, t) in own.index]:
            s = site.loc[(p, t)] if (p, t) in site.index else pd.Series(dtype=float)
            cells = [f3(s.get("stations"), 0), f3(s.get("r2")), f3(s.get("spearman")), f3(s.get("top20_precision"), 2), f3(s.get("factor2"), 2)]
            for k in ("lake", "river"):
                r = ty.loc[(p, t, k)] if (p, t, k) in ty.index else pd.Series(dtype=float)
                cells += [f3(r.get("n"), 0), f3(r.get("rmse")), f3(r.get("crps")), f3(r.get("r2"))]
            L.append(TNAME[t] + " & " + " & ".join(cells) + r" \\")
        return L
    blocks("tab_supp_site", 13, r"Target & Stations & $R^2$ & $\rho$ & Top 20\% & $\times$2 & Lake records & RMSE & CRPS & $R^2$ & River records & RMSE & CRPS & $R^2$", site_rows)

    # data table and data numbers (2023-24 dataset)
    D = ROOT / "ext/data"
    v = pd.read_csv(D / "insitu_visits.csv", parse_dates=["sample_time"], low_memory=False)
    pr = pd.read_csv(D / "pairs_w30.csv", usecols=["visit_id", "item_id", "station_id", "dt_days", "n_water"])
    paired = v[v.visit_id.isin(pr.visit_id)]
    L = [r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule", r"Target & Unit & Visits & Scored & Stations & Below limit & Median & 5th pct. & 95th pct. \\", r"\midrule"]
    fmt = lambda a: f"{a:.2f}" if a < 10 else f"{a:.0f}"
    for t in TNAME:
        x = v[t].dropna(); q = x.quantile([0.5, 0.05, 0.95]).values
        L.append(f"{TNAME[t]} & {UNIT[t]} & {len(x):,} & {paired[t].notna().sum():,} & {paired.loc[paired[t].notna(), 'station_id'].nunique()} & {int(v[t + '_lt'].sum())} & {fmt(q[0])} & {fmt(q[1])} & {fmt(q[2])} \\\\")
    write("tab_data", L + [r"\bottomrule", r"\end{tabular}"])
    nv = v.groupby("station_id").size(); na = pr.groupby("visit_id").size(); near = pr.assign(a=pr.dt_days.abs()).groupby("visit_id").a.min()
    p90 = pd.read_csv(D / "pairs_w90.csv", usecols=["station_id", "item_id"]).drop_duplicates(); aps = p90.groupby("station_id").size()
    num.update({"visits": f"{len(v):,}", "stations": str(v.station_id.nunique()), "scored": f"{len(paired):,}", "pairs": f"{len(pr):,}", "acq": f"{len(p90):,}",
                "d.visits.med": f"{nv.median():.0f}", "d.visits.max": f"{nv.max():.0f}", "d.acq.med": f"{na.median():.0f}", "d.acq.max": f"{na.max():.0f}",
                "d.near.med": f"{near.median():.1f}", "d.near3": f"{100 * (near <= 3).mean():.0f}", "d.aps.med": f"{aps.median():.0f}", "d.aps.min": f"{aps.min():.0f}", "d.aps.max": f"{aps.max():.0f}",
                "d.ntargets": f"{v[list(TNAME)].notna().sum(1).mean():.1f}", "d.summer": f"{100 * v.sample_time.dt.month.between(5, 9).mean():.0f}"})
    for k, n in v.drop_duplicates("station_id").EnvironmentType.fillna("unknown").str.split(",").str[0].value_counts().items():
        num[f"type.{k}"] = str(n)

    # test records per protocol, scores and differences for the text
    for p in PROT:
        num[f"n.rec.{p}"] = f"{int(own.loc[p].n.sum()):,}"; num[f"n.targets.{p}"] = str(int(macro.loc[(p, P), "targets"]))
        test = pd.read_csv(ROOT / DATA[p] / "results" / f"{p}_w30/predictions_twolevel.csv", usecols=["visit_id"]).visit_id.unique()
        tv = pd.read_csv(ROOT / DATA[p] / "data/insitu_visits.csv", usecols=["visit_id", "station_id", "EnvironmentType"], low_memory=False)
        tv = tv[tv.visit_id.isin(test)]
        num[f"n.vis.{p}"] = f"{len(tv):,}"; num[f"n.st.{p}"] = str(tv.station_id.nunique())
        for k, n in tv.drop_duplicates("station_id").EnvironmentType.fillna("unknown").str.split(",").str[0].value_counts().items():
            num[f"n.type.{p}.{k.replace(' ', '')}"] = str(n)
        for m, _, s in SAT + REF + ABL:
            if (p, m) in macro.index:
                r = macro.loc[(p, m)]
                for c, k in (("crps", "crps"), ("rmse_log", "rmse"), ("mae_log", "mae"), ("r2", "r2"), ("r2_within", "r2w"), ("cov50", "cov50"), ("cov90", "cov90"), ("crpss_vs_clim", "crpss"), ("ece", "ece"), ("sd_mean", "sd")):
                    num[f"{k}.{p}.{s}"] = f3(r[c])
                if m in PER_RECORD:
                    num[f"rhoes.{p}.{s}"] = f3(r["err_unc_spearman"])
            if (p, m) in ab.index:
                r = ab.loc[(p, m)]
                num[f"dcrps.{p}.{s}"] = ci(r.d_crps, r.crps_lo, r.crps_hi); num[f"drmse.{p}.{s}"] = ci(r.d_rmse, r.rmse_lo, r.rmse_hi)
            if (p, m) in holm_p:
                num[f"holm.{p}.{s}"] = "$<$0.001" if holm_p[(p, m)] < 0.001 else f3(holm_p[(p, m)])

    num["records"] = num["n.rec.spatial"]  # every scored visit is a test record once under spatial blocks

    # what the retrieval of SLATE follows: station averages against change over time (s4_retrieval.py, pairs within 30 days)
    for p in PROT:
        sv = pd.read_csv(S4(p)).query("train_days == 30")
        for part in ("between", "within"):
            num[f"sv.{part}.min.{p}"], num[f"sv.{part}.max.{p}"] = f"{sv[f'corr_{part}'].min():.2f}", f"{sv[f'corr_{part}'].max():.2f}"
        if p == "spatial":
            claims.append(("retrieval: correlation between station averages above the one over time for every target, intervals apart", bool((sv.between_lo > sv.within_hi).all())))

    # Section 4.1: what the retrieval follows, per target (spatial blocks, retrieval trained on pairs within 30 days)
    sv = pd.read_csv(S4("spatial")).query("train_days == 30").set_index("target")
    L = [r"\begin{tabular}{@{}lrrcc@{}}", r"\toprule", r"Target & Stations & Visits & Between stations (95\% interval) & Within stations (95\% interval) \\", r"\midrule"]
    L += [f"{TNAME[t]} & {int(sv.loc[t, 'stations'])} & {int(sv.loc[t, 'visits']):,} & {ci(sv.loc[t, 'corr_between'], sv.loc[t, 'between_lo'], sv.loc[t, 'between_hi'], 2)} & "
          f"{ci(sv.loc[t, 'corr_within'], sv.loc[t, 'within_lo'], sv.loc[t, 'within_hi'], 2)} \\\\" for t in TNAME]
    write("tab_corr", L + [r"\bottomrule", r"\end{tabular}"])

    # supplement: what the validation fold chooses (share of the fold, target and seed cases, in per cent)
    pct = lambda x: f"{100 * x:.0f}"
    L = [r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Level estimator} & Cross-target & \multicolumn{3}{c}{Weight $\lambda_k$} & Fit on all \\",
         r"Protocol & mean & weighted & median & level used & 0 & 0.5 & 1 & training blocks \\", r"\midrule"]
    for p in PROT:
        c = pd.read_csv(ROOT / DATA[p] / "results" / f"{p}_w30/twolevel_choices.csv")
        est, lam = c.site_estimator.value_counts(normalize=True), c["lambda"].value_counts(normalize=True)
        L.append(PROT[p] + " & " + " & ".join([pct(est.get(k, 0)) for k in ("mean", "weighted", "median")] + [pct(c.cross_target.mean())] + [pct(lam.get(k, 0)) for k in (0.0, 0.5, 1.0)] + [pct(c.in_sample.mean())]) + r" \\")
        num[f"ch.w.{p}"] = pct(est.get("weighted", 0))
    write("tab_supp_choices", L + [r"\bottomrule", r"\end{tabular}"])
    num["ch.w.lo"], num["ch.w.hi"] = str(min(int(num[f"ch.w.{p}"]) for p in PROT)), str(max(int(num[f"ch.w.{p}"]) for p in PROT))

    # claims of the text, then every verdict
    V = {(p, m): (crps_verdict(r), verdict(r.rmse_lo, r.rmse_hi)) for (p, m), r in ab.iterrows()}
    both = lambda m, prots, want: all(V.get((p, m)) == (want, want) for p in prots)
    unseen, old = ["spatial", "basin", "station"], ["spatial", "basin", "station", "time"]  # old: built from the stations of 2023-2024
    for m, label in (("B_gbm", "nearest-image boosting"), ("B_MDN", "the mixture density network"), ("M0_climatology", "climatology")):
        claims.append((f"SLATE ahead of {label} on CRPS and RMSE under all five protocols", both(m, PROT, "ahead")))
    claims.append(("SLATE ahead of GP fusion on RMSE under all five protocols", all(V[(p, "GP_fusion")][1] == "ahead" for p in PROT)))
    claims.append(("RMSE difference to every satellite model established on spatial, basin, station", all(V[(p, m)][1] == "ahead" for p in unseen for m in sat[1:])))
    claims.append(("CRPS difference to every satellite model established on spatial, station", all(V[(p, m)][0] == "ahead" for p in ("spatial", "station") for m in sat[1:])))
    claims.append(("SLATE ahead of pooled boosting 30 d on spatial, basin, station, time", both("B_gbm_all_land_img", old, "ahead")))
    claims.append(("SLATE ahead of station-wide boosting where test stations have no record (spatial, basin, station, 2025 new)", both("B_gbm_all_land_stn_img", unseen + ["new25"], "ahead")))
    claims.append(("time hold-out: SLATE ahead of GP fusion, MDN, nearest-image and pooled boosting", all(both(m, ["time"], "ahead") for m in ("GP_fusion", "B_MDN", "B_gbm", "B_gbm_all_land_img"))))
    claims.append(("SLATE ahead of interpolation on spatial blocks, river basins, time hold-out", both("REF_idw", ["spatial", "basin", "time"], "ahead")))
    claims.append(("image features: SLATE ahead of the version without them under all five protocols", both("A_no_images", PROT, "ahead")))
    for c in ("crps", "rmse_log"):
        lowest = [p for p in PROT if round(macro.loc[(p, P), c], 3) == round(macro.loc[[(p, m) for m in sat], c].min(), 3)]
        claims.append((f"SLATE has the lowest {c} of the satellite rows on spatial, basin, station, 2025 new (lowest on: {', '.join(lowest)})", set(unseen + ["new25"]) <= set(lowest)))
    # every paired CRPS comparison of the comparison rows (Fig. 4)
    cmp_rows = [m for m, *_ in SAT[1:] + REF]; tally = pd.Series([V[(p, m)][0] for p in PROT for m in cmp_rows if (p, m) in V]).value_counts()
    num.update({"n.cmp": str(int(tally.sum())), "n.ahead": str(int(tally.get("ahead", 0))), "n.ns": str(int(tally.get("ns", 0))), "n.behind": str(int(tally.get("behind", 0)))})
    claims.append(("the rows ahead of SLATE on CRPS are station-wide boosting and station history under the time hold-out, and no other",
                   {k for k in V if k[1] in cmp_rows and V[k][0] == "behind"} == {("time", "B_gbm_all_land_stn_img"), ("time", "REF_history_season")}))
    claims.append(("2025 new stations: five of eight CRPS differences established (MDN, nearest image, station-wide, climatology, season only)",
                   {m for m in cmp_rows if V.get(("new25", m), ("",))[0] == "ahead"} == {"B_MDN", "B_gbm", "B_gbm_all_land_stn_img", "M0_climatology", "REF_season"}))
    claims.append(("2025 new stations: CRPS differences to pooled boosting, GP fusion, interpolation positive and not established", all(V[("new25", m)][0] == "ns" and ab.loc[("new25", m), "d_crps"] > 0 for m in ("B_gbm_all_land_img", "GP_fusion", "REF_idw"))))
    claims.append(("station groups: interpolation is the only comparison row not established", {m for m in cmp_rows if ("station", m) in V and V[("station", m)][0] != "ahead"} == {"REF_idw"}))
    claims.append(("river basins: GP fusion CRPS is the only comparison row not established", {m for m in cmp_rows if ("basin", m) in V and V[("basin", m)][0] != "ahead"} == {"GP_fusion"}))
    claims.append(("the 30-day level costs more CRPS than the lead over GP fusion, spatial blocks", bool(ab.loc[("spatial", "A_visit30"), "d_crps"] > ab.loc[("spatial", "GP_fusion"), "d_crps"])))
    # screened acquisitions (S8): SLATE on all acquisitions against screened SLATE and screened GP fusion, spatial blocks
    for k, m in (("all", "SLATE, unscreened"), ("scr", P), ("gp", "GP fusion, screened")):
        num[f"scr.crps.{k}"] = f3(sc.loc[("spatial", m), "crps"])
    r = sc.loc[("spatial", "SLATE, unscreened")]; num["scr.dall"] = ci(r.d_crps, r.crps_lo, r.crps_hi)
    claims.append(("screened records, spatial: SLATE on all acquisitions better than screened SLATE, interval excluding zero", bool(r.crps_hi < 0)))
    claims.append(("screened records: SLATE on all acquisitions never worse than screened SLATE with an interval excluding zero", not any(sc.loc[(p, "SLATE, unscreened"), "crps_lo"] > 0 for p in PROT)))
    gap = pd.Series({p: sc.loc[(p, "SLATE, unscreened"), "crps"] - sc.loc[(p, "GP fusion, screened"), "crps"] for p in PROT})  # positive: screened GP fusion lower
    num["scr.gap.lo"], num["scr.gap.hi"] = f3(gap.drop("time").min()), f3(gap.drop("time").max())
    num["scr.crps.time.all"], num["scr.crps.time.gp"] = f3(sc.loc[("time", "SLATE, unscreened"), "crps"]), f3(sc.loc[("time", "GP fusion, screened"), "crps"])
    claims.append(("screened records: screened GP fusion lower than SLATE on all acquisitions by 0.000-0.012 on the four protocols without station records, higher under the time hold-out",
                   bool((gap.drop("time") >= 0).all() and gap.drop("time").max() < 0.012 and gap["time"] < 0)))
    # ablations (text_ablation.tex)
    nested = [m for m, *_ in ABL[:5]]
    for m, label in (("A_visit30", "the 30-day level"), ("A_nowater", "the version without water spectrum and image features")):
        claims.append((f"ablation: SLATE ahead of {label} under all five protocols", both(m, PROT, "ahead")))
    claims.append(("ablation: season-only change term behind SLATE on spatial, basin, station, time", both("A_season", old, "ahead")))
    claims.append(("ablation: absolute-error loss behind SLATE on spatial, time (both scores) and on station (RMSE)", both("A_absloss", ["spatial", "time"], "ahead") and V[("station", "A_absloss")][1] == "ahead"))
    claims.append(("ablation: all five nested models behind SLATE on spatial, station, time", all(both(m, ["spatial", "station", "time"], "ahead") for m in nested)))
    claims.append(("ablation, basin: the three lower nested rows behind SLATE", all(both(m, ["basin"], "ahead") for m in nested[2:])))
    claims.append(("ablation: without the four upper components (row T1) behind SLATE on spatial, basin, station, time", both("T1_site_weighted", old, "ahead")))
    claims.append(("ablation, 2025 new: the five nested models are within their intervals of SLATE", all(V[("new25", m)] == ("ns", "ns") for m in nested)))
    c90, c50 = (macro.loc[[(p, P) for p in old], c].to_numpy() for c in ("cov90", "cov50"))
    num["cov50.lo"], num["cov50.hi"] = f3(c50.min()), f3(c50.max()); num["cov90.lo"], num["cov90.hi"] = f3(c90.min()), f3(c90.max())
    all5 = macro.loc[[(p, P) for p in PROT]]; num["cov90.lo5"], num["cov90.hi5"] = f3(all5.cov90.min(), 2), f3(all5.cov90.max(), 2); num["ece.lo"], num["ece.hi"] = f3(all5.ece.min()), f3(all5.ece.max())
    claims.append(("SLATE 90% coverage within 0.01 of nominal on spatial, basin, station, time", bool((abs(c90 - 0.9) < 0.0105).all())))
    tp = rd("target_paired").set_index(["protocol", "target"])
    for (p, t), r in tp.iterrows():
        num[f"dgp.{t}.{p}"] = ci(r.d_crps, r.crps_lo, r.crps_hi)
    claims.append(("chlorophyll-a: GP fusion ahead of SLATE on CRPS, interval excluding zero, on spatial, basin, station, time", [p for p in PROT if (p, "chl_a") in tp.index and tp.loc[(p, "chl_a"), "crps_hi"] < 0] == old))
    claims.append(("the other six targets: SLATE has the lower CRPS than GP fusion under every protocol", bool((tp.drop("chl_a", level="target").d_crps > 0).all())))
    claims.append(("chlorophyll-a has the highest within-station R2 of SLATE under every protocol", all(own.loc[p].r2_within.idxmax() == "chl_a" for p in PROT)))
    claims.append(("within-station R2: interval above zero for turbidity and total nitrogen on every protocol, for chl-a on spatial, basin, station, time",
                   all(own.loc[(p, t), "r2_within_lo"] > 0 for p in PROT for t in ("turbidity", "tn")) and all(own.loc[(p, "chl_a"), "r2_within_lo"] > 0 for p in old)))
    claims.append(("chl-a has at least 200 records on spatial, basin, station, time", all(own.loc[(p, "chl_a"), "n"] >= 200 for p in old)))

    # supplement: CRPS per target of SLATE and GP fusion with the paired difference (plain table; author, 2026-11-29)
    gp = mt[mt.model == "GP_fusion"].set_index(["protocol", "target"]).crps

    def gp_rows(p):
        L = []
        for t in [t for t in TNAME if (p, t) in tp.index]:
            r = tp.loc[(p, t)]; s = ci(r.d_crps, r.crps_lo, r.crps_hi)
            L.append(f"{TNAME[t]} & {f3(own.loc[(p, t), 'crps'])} & {f3(gp[(p, t)])} & " + {"ahead": rf"\textbf{{{s}}}", "behind": rf"\underline{{{s}}}"}.get(verdict(r.crps_lo, r.crps_hi), s) + r" \\")
        return L
    blocks("tab_supp_target_gp", 3, r"Target & SLATE & Gaussian-process fusion & $\Delta$CRPS (95\% interval)", gp_rows)
    lines = [f"{'OK  ' if ok else 'FAIL'} {c}" for c, ok in claims]
    names = dict([(m, l) for m, l, _ in SAT + REF + ABL + ABL_SUPP])
    lines += ["", "Verdicts, CRPS / RMSE (ahead = SLATE better, interval excludes zero; behind = the other row better; ns = not established)"]
    lines += [f"     {p:8s} {names[m]:55s} {c} / {r}" for (p, m), (c, r) in sorted(V.items(), key=lambda kv: (list(PROT).index(kv[0][0]), kv[0][1])) if m in names]
    (GEN / "claims.txt").write_text("\n".join(lines) + "\n")
    assert all(k.replace(".", "").replace("_", "").isalnum() for k in num), [k for k in num if not k.replace(".", "").replace("_", "").isalnum()]
    (GEN / "numbers.tex").write_text("\\makeatletter\n" + "".join(f"\\@namedef{{n@{k}}}{{{val}}}\n" for k, val in sorted(num.items())) + "\\makeatother\n")
    print("\n".join(l for l in lines if l.startswith("FAIL")) or "all claims hold"); print(len(num), "numbers,", len(list(GEN.glob("tab_*.tex"))), "table files in", GEN)


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
