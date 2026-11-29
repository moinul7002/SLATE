"""EX2: two-level model, scored on VALIDATION folds only (test folds are never read here).

EX1 showed that station-constant inputs let trees memorise training stations, and that per-acquisition
retrievals are noisier over time than a constant. So: keep the retrieval per acquisition, and split
the prediction into a site level and a change over time.

  r_j      retrieval from one acquisition (boosting on spectrum + quality), cross-fitted on training folds
  S        site level  = mean of r_j over ALL the station's acquisitions (window -> infinity)
  L30, L7  local level = mean of r_j within 30 / 7 days of the visit
  anomaly  y - (station mean of y), learned from training stations only, from season and (L - S)

Candidates:  P0 = L30 (pooled 30-day baseline)   P1 = S   P1c = a + b S (linear recalibration)
             P2 = P1c + anomaly model   P3 = S + anomaly   P4 = precision-weighted S   P4med = median   P5 = P4 + anomaly
Output: results/ex2_site_plus_anomaly.csv
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from ck5_experiments import OUT, TARGETS
from ex1_candidates import build

GBM = dict(max_iter=300, learning_rate=0.05, early_stopping=True, random_state=0)


def run(protocol="spatial", targets=TARGETS):
    p, G = build_all()
    cols = [c for c in G["base"] if c != "adt"]  # a retrieval of the water at acquisition time; the offset is used later, not here
    fold = p[f"fold_{protocol}"].values
    adoy = pd.to_datetime(p["acq_time"]).dt.dayofyear * 2 * np.pi / 365.25
    p["a_sin"], p["a_cos"] = np.sin(adoy), np.cos(adoy)
    qcols = ["q_logn", "n_used", "dist_m", "frac_cloud", "frac_shadow", "frac_snow", "frac_cirrus_used", "q_spread", "cos_sza", "a_sin", "a_cos"]
    out = []
    for f in range(5):
        va_f = (f + 1) % 5; tr_folds = [k for k in range(5) if k not in (f, va_f)]
        for t in targets:
            y = np.log(p[t].where(p[t] > 0)); lab = y.notna().values & (p["adt"].values <= 30)
            tr = np.isin(fold, tr_folds)
            mu, sd = y[tr & lab].mean(), y[tr & lab].std(); z = ((y - mu) / sd).values
            r = np.full(len(p), np.nan)
            for k in tr_folds:  # cross-fit so training-station retrievals are as honest as validation ones
                fit = tr & lab & (fold != k)
                r[fold == k] = HistGradientBoostingRegressor(**GBM).fit(p.loc[fit, cols], z[fit]).predict(p.loc[fold == k, cols])
            r[fold == va_f] = HistGradientBoostingRegressor(**GBM).fit(p.loc[tr & lab, cols], z[tr & lab]).predict(p.loc[fold == va_f, cols])
            # precision of each retrieval from its quality and season (ice, low sun, few pixels), fitted on cross-fitted training residuals
            e2 = np.log((r - z) ** 2 + 1e-3)
            vm = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=7, early_stopping=True, random_state=0).fit(p.loc[tr & lab, qcols], e2[tr & lab])
            w = 1 / np.exp(vm.predict(p[qcols]))
            d = p[["visit_id", "station_id", "item_id", "adt", "doy_sin", "doy_cos"]].assign(r=r, z=z, fold=fold, w=w, rw=r * w)
            d = d[d["fold"] != f]
            S = d.drop_duplicates(["station_id", "item_id"]).groupby("station_id")["r"].agg(S="mean", n_acq="size")
            vis = d[d["z"].notna()].groupby("visit_id").agg(st=("station_id", "first"), fold=("fold", "first"), z=("z", "first"), ds=("doy_sin", "first"), dc=("doy_cos", "first"))
            vis["L30"] = d[d.adt <= 30].groupby("visit_id")["r"].mean(); vis["L7"] = d[d.adt <= 7].groupby("visit_id")["r"].mean()
            vis["n30"] = d[d.adt <= 30].groupby("visit_id").size()
            u = d.drop_duplicates(["station_id", "item_id"]).groupby("station_id")[["rw", "w"]].sum(); S["Sw"] = u["rw"] / u["w"]
            S["Smed"] = d.drop_duplicates(["station_id", "item_id"]).groupby("station_id")["r"].median()
            vis = vis.dropna(subset=["L30"]).join(S, on="st")
            vis["d30"], vis["d7"] = vis["L30"] - vis["S"], (vis["L7"] - vis["S"]).fillna(0)
            a, b = vis[vis.fold != va_f], vis[vis.fold == va_f].copy()
            lin = LinearRegression().fit(a[["S"]], a["z"]); b["P1c"] = lin.predict(b[["S"]])
            an = a[a.groupby("st")["z"].transform("size") >= 3].copy()
            an["dz"] = an["z"] - an.groupby("st")["z"].transform("mean")
            feats = ["ds", "dc", "d30", "d7", "S", "n30"]
            b["P2"] = b["P1c"] + HistGradientBoostingRegressor(max_iter=200, learning_rate=0.03, max_leaf_nodes=7, early_stopping=True, random_state=0).fit(an[feats], an["dz"]).predict(b[feats])
            b["P0"], b["P1"] = b["L30"], b["S"]
            anom = b["P2"] - b["P1c"]
            b["P3"], b["P4"], b["P4med"], b["P5"] = b["S"] + anom, b["Sw"], b["Smed"], b["Sw"] + anom
            multi = b.groupby("st")["z"].transform("size") >= 3
            za = b["z"] - b.groupby("st")["z"].transform("mean")
            for c in ["P0", "P1", "P1c", "P2", "P3", "P4", "P4med", "P5"]:
                pa = b[c] - b.groupby("st")[c].transform("mean")
                out.append({"fold": f, "target": t, "cand": c, "n": len(b), "sse": ((b.z - b[c]) ** 2).sum(), "sst": ((b.z - b.z.mean()) ** 2).sum(),
                            "sse_w": ((za - pa)[multi] ** 2).sum(), "sst_w": (za[multi] ** 2).sum()})
    return pd.DataFrame(out)


def build_all():
    import ex1_candidates as e
    e.WINDOW = 90  # keep every acquisition; windows are applied here
    return build()


if __name__ == "__main__":
    res = run(targets=[t for t in TARGETS if t != "chl_a"]); res.to_csv(OUT / "results/ex2_site_plus_anomaly.csv", index=False)
    g = res.groupby(["cand", "target"])[["n", "sse", "sst", "sse_w", "sst_w"]].sum()
    g["rmse"], g["r2"], g["r2_within"] = np.sqrt(g.sse / g.n), 1 - g.sse / g.sst, 1 - g.sse_w / g.sst_w
    pd.set_option("display.width", 200)
    for m in ["rmse", "r2", "r2_within"]:
        tab = g[m].unstack("target"); tab["MACRO"] = tab.mean(1); print("\n" + m); print(tab.round(3).to_string())
