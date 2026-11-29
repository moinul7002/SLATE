"""EX3: routes against the remaining limits, scored on VALIDATION folds only (test folds are never read here).

Mean (skill over time, and level):
  P3     site mean + change-over-time term                     (the current two-level form)
  Px     P3 with the local-minus-site retrievals of ALL targets as inputs (turbidity may inform suspended solids)
  Ps     site mean + spectral-anomaly term: boosting from (spectrum - station median spectrum) of acquisitions
         within 7 days to (label - station mean label); both sides have the station removed
  Pa     site mean + average of the two terms
  Pk     P3 with the site level replaced by a ridge stack of the site levels of all targets
Spread (sharpness on unseen stations), all on the P3 mean, fitted on cross-fitted training residuals, one scale on validation:
  U0 constant   U1 isotonic in the predicted mean   U2 shallow boosting on mean, disagreement, counts
  cov90_train_scale: coverage on validation when the constant comes from cross-fitted TRAINING residuals only
Output: results/ex3_limits.csv, results/ex3_spread.csv
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import RidgeCV
from ck5_experiments import BANDS, OUT, TARGETS
import ex1_candidates as e

GBM = dict(max_iter=300, learning_rate=0.05, early_stopping=True, random_state=0)
SMALL = dict(max_iter=200, learning_rate=0.03, max_leaf_nodes=7, early_stopping=True, random_state=0)
SPEC = [f"r_{b}" for b in BANDS]


def crps(y, m, s):
    z = (y - m) / s
    return float((s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))).mean())


def run(protocol="spatial"):
    e.WINDOW = 90
    p, G = e.build(); p = p.reset_index(drop=True)
    cols = [c for c in G["base"] if c != "adt"] + G["land"]
    fold = p[f"fold_{protocol}"].values
    out, spread = [], []
    for f in range(5):
        va_f = (f + 1) % 5; tr_folds = [k for k in range(5) if k not in (f, va_f)]
        tr, keep = np.isin(fold, tr_folds), fold != f
        acq = keep & ~p.duplicated(["station_id", "item_id"]).values
        med = p[acq].groupby("station_id")[SPEC].median()
        An = (p[SPEC] - med.reindex(p["station_id"]).values).add_prefix("an_")
        R, Z, LAB = {}, {}, {}
        for t in TARGETS:
            y = np.log(p[t].where(p[t] > 0)); lab = y.notna().values & (p["adt"].values <= 30)
            vy = p[tr & lab].drop_duplicates("visit_id")[t].pipe(np.log); z = ((y - vy.mean()) / vy.std()).values
            r = np.full(len(p), np.nan)
            for k in tr_folds:
                fit = tr & lab & (fold != k)
                r[fold == k] = HistGradientBoostingRegressor(**GBM).fit(p.loc[fit, cols], z[fit]).predict(p.loc[fold == k, cols])
            r[fold == va_f] = HistGradientBoostingRegressor(**GBM).fit(p.loc[tr & lab, cols], z[tr & lab]).predict(p.loc[fold == va_f, cols])
            R[t], Z[t], LAB[t] = r, z, lab
        d = p[["visit_id", "station_id", "adt", "doy_sin", "doy_cos"]].assign(fold=fold, **{f"r_{t}": R[t] for t in TARGETS})[keep]
        rc = [f"r_{t}" for t in TARGETS]
        S = d[acq[keep]].groupby("station_id")[rc].mean().add_prefix("S_")
        Ssd = d[acq[keep]].groupby("station_id")[rc].std().fillna(0).add_prefix("sd_"); Sn = np.log(d[acq[keep]].groupby("station_id").size()).rename("s_n")
        V = d.groupby("visit_id").agg(st=("station_id", "first"), fold=("fold", "first"), ds=("doy_sin", "first"), dc=("doy_cos", "first"))
        V = V.join(d[d.adt <= 30].groupby("visit_id")[rc].mean().add_prefix("L30_")).join(d[d.adt <= 7].groupby("visit_id")[rc].mean().add_prefix("L7_"))
        V["n30"] = d[d.adt <= 30].groupby("visit_id").size(); V = V.join(S, on="st").join(Ssd, on="st").join(Sn, on="st")
        for t in TARGETS:
            V[f"d30_{t}"], V[f"d7_{t}"] = V[f"L30_r_{t}"] - V[f"S_r_{t}"], (V[f"L7_r_{t}"] - V[f"S_r_{t}"]).fillna(0)
        for t in TARGETS:
            z = pd.Series(Z[t][LAB[t]], index=p.loc[LAB[t], "visit_id"]).groupby(level=0).first()
            vis = V.join(z.rename("z"), how="inner").dropna(subset=[f"L30_r_{t}"])
            if (vis.fold == va_f).sum() < 10:
                continue
            vis["S"] = vis[f"S_r_{t}"]
            a = vis[vis.fold != va_f]; an = a[a.groupby("st")["z"].transform("size") >= 3].copy(); an["dz"] = an["z"] - an.groupby("st")["z"].transform("mean")
            f0 = ["ds", "dc", f"d30_{t}", f"d7_{t}", "S", "n30"]
            fx = f0 + [c for u in TARGETS if u != t for c in (f"d30_{u}", f"d7_{u}")]
            vis["A0"] = HistGradientBoostingRegressor(**SMALL).fit(an[f0], an["dz"]).predict(vis[f0])
            vis["Ax"] = HistGradientBoostingRegressor(**SMALL).fit(an[fx], an["dz"]).predict(vis[fx])
            # spectral anomaly: pairs within 7 days, station median spectrum removed
            pr = p[["visit_id", "station_id", "doy_sin", "doy_cos", "cos_sza", "q_logn"]].join(An); sf = list(An.columns) + ["doy_sin", "doy_cos", "cos_sza", "q_logn"]
            near7 = keep & LAB[t] & (p["adt"].values <= 7); trp = near7 & p["visit_id"].isin(an.index).values
            if trp.sum() >= 100:
                sm = HistGradientBoostingRegressor(**SMALL).fit(pr.loc[trp, sf], an["dz"].reindex(pr.loc[trp, "visit_id"]).values)
                vis["As"] = pd.Series(sm.predict(pr.loc[near7, sf]), index=pr.loc[near7, "visit_id"]).groupby(level=0).mean().reindex(vis.index).fillna(0).values
            else:
                vis["As"] = 0.0
            sc = [f"S_r_{u}" for u in TARGETS]
            vis["Sk"] = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(a[sc], a["z"]).predict(vis[sc])
            vis["P1"], vis["P3"], vis["Px"], vis["Ps"] = vis["S"], vis["S"] + vis["A0"], vis["S"] + vis["Ax"], vis["S"] + vis["As"]
            vis["Pa"], vis["Pk"] = vis["S"] + (vis["A0"] + vis["As"]) / 2, vis["Sk"] + vis["A0"]
            b = vis[vis.fold == va_f]; multi = b.groupby("st")["z"].transform("size") >= 3; za = b["z"] - b.groupby("st")["z"].transform("mean")
            for c in ["P1", "P3", "Px", "Ps", "Pa", "Pk"]:
                pa = b[c] - b.groupby("st")[c].transform("mean")
                out.append({"fold": f, "target": t, "cand": c, "n": len(b), "sse": ((b.z - b[c]) ** 2).sum(), "sst": ((b.z - b.z.mean()) ** 2).sum(),
                            "sse_w": ((za - pa)[multi] ** 2).sum(), "sst_w": (za[multi] ** 2).sum()})
            # spread on the P3 mean
            a = vis[vis.fold != va_f]; ea, eb = (a.z - a.P3), (b.z - b.P3)
            vis["sdk"], vis["absA"] = vis[f"sd_r_{t}"], vis["A0"].abs(); uf = ["P3", "sdk", "s_n", "n30", "absA"]; a, b = vis[vis.fold != va_f], vis[vis.fold == va_f]
            raw = {"U0": np.ones(len(vis)),
                   "U1": np.sqrt(np.clip(IsotonicRegression(out_of_bounds="clip").fit(a.P3, ea ** 2).predict(vis.P3), 1e-3, None)),
                   "U2": np.sqrt(np.exp(HistGradientBoostingRegressor(**{**SMALL, "max_leaf_nodes": 4, "min_samples_leaf": 60}).fit(a[uf], np.log(ea ** 2 + 1e-3)).predict(vis[uf])))}
            vb = (vis.fold == va_f).values
            for c, s in raw.items():
                sb = s[vb] * np.sqrt(((eb / s[vb]) ** 2).mean())
                spread.append({"fold": f, "target": t, "cand": c, "n": len(b), "crps": crps(b.z, b.P3, sb), "spearman": spearmanr(eb.abs(), sb).statistic if sb.std() > 1e-9 else 0.0,
                               "cov90_train_scale": float((eb.abs() <= 1.645 * np.sqrt((ea ** 2).mean())).mean()), "cov90_val_scale": float((eb.abs() <= 1.645 * sb).mean())})
        print("fold", f, "done", flush=True)
    return pd.DataFrame(out), pd.DataFrame(spread)


if __name__ == "__main__":
    res, sp = run(); res.to_csv(OUT / "results/ex3_limits.csv", index=False); sp.to_csv(OUT / "results/ex3_spread.csv", index=False)
    g = res.groupby(["cand", "target"])[["n", "sse", "sst", "sse_w", "sst_w"]].sum()
    g["rmse"], g["r2"], g["r2_within"] = np.sqrt(g.sse / g.n), 1 - g.sse / g.sst, 1 - g.sse_w / g.sst_w
    pd.set_option("display.width", 220)
    for m in ["rmse", "r2", "r2_within"]:
        tab = g[m].unstack("target"); tab["MACRO6"] = tab.drop(columns="chl_a").mean(1); print("\n" + m); print(tab.round(3).to_string())
    for m in ["crps", "spearman", "cov90_train_scale", "cov90_val_scale"]:
        tab = sp.groupby(["cand", "target"])[m].mean().unstack("target"); tab["MACRO6"] = tab.drop(columns="chl_a").mean(1); print("\nspread " + m); print(tab.round(3).to_string())
