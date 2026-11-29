"""CK5: nested models M0-M4 and external baselines on identical folds, per-record predictions.

Input : data/insitu_visits.csv, data/pairs.csv, data/folds.csv
Output: results/{protocol}/predictions.csv   one row per (model, seed, visit, target): mean, sd (log space)
        results/{protocol}/params.csv        learned / plug-in drift parameters per fold
        checkpoints/ck5_{protocol}.json
Usage : python ck5_experiments.py --protocol spatial|station [--seeds 3] [--quick]

All models predict standardised log concentration. Inputs are satellite-derived only.
Every model gets the same post-hoc step: one variance scale per target fitted on the inner
validation fold. Raw and recalibrated standard deviations are both stored.
"""
from __future__ import annotations
import os
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import curve_fit
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
DEV = os.environ.get("CK5_DEVICE", "cpu")  # networks are built on the CPU (same initial weights for a seed), then moved
OUT = Path(os.environ.get("MTSPECT_OUT", Path(__file__).resolve().parents[1]))  # MTSPECT_OUT=.../ext selects the extended dataset
TARGETS = ["turbidity", "tss", "colour", "chl_a", "tn", "tp", "conductivity"]
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
XCOLS = [f"r_{b}" for b in BANDS] + ["cos_sza"]
QCOLS = ["q_logn", "q_logused", "q_dist", "frac_cloud", "frac_shadow", "frac_snow", "frac_cirrus_used", "q_spread"]
K = len(TARGETS)
GRID = [{"hidden": 64, "wd": 1e-4}, {"hidden": 64, "wd": 1e-2}, {"hidden": 128, "wd": 1e-4}, {"hidden": 128, "wd": 1e-2}]


# ---------------------------------------------------------------- data
def screen(pairs):
    """Water screening (revision plan F), on only with SCREEN=1: little cloud, shadow and snow, at least 4 water pixels."""
    if os.environ.get("SCREEN", "") != "1":
        return pairs
    return pairs[(pairs["frac_cloud"] <= 0.2) & (pairs["frac_shadow"] <= 0.2) & (pairs["frac_snow"] <= 0.05) & (pairs["n_water"] >= 4)].reset_index(drop=True)


def load(sfx=""):
    visits = pd.read_csv(OUT / "data/insitu_visits.csv", parse_dates=["sample_time"])
    pairs = screen(pd.read_csv(OUT / f"data/pairs{sfx}.csv"))
    folds = pd.read_csv(OUT / "data/folds.csv")
    pairs["q_logn"] = np.log1p(pairs["n_water"]); pairs["q_logused"] = np.log1p(pairs["n_used"])
    pairs["q_dist"] = pairs["dist_m"] / 100.0; pairs["q_spread"] = np.log(pairs["spread_b04"].clip(lower=1e-4))
    pairs["adt"] = pairs["dt_days"].abs()
    for b in BANDS:  # log reflectance: band ratios become differences, as in bio-optical algorithms
        pairs[f"r_{b}"] = np.log(pairs[f"r_{b}"].clip(lower=1e-3))
    JMAX = 8 if not sfx else int(pairs.groupby("visit_id").size().max())
    pairs = pairs.sort_values(["visit_id", "adt"]).groupby("visit_id").head(JMAX)
    v = visits[visits["visit_id"].isin(pairs["visit_id"])].merge(folds, on="station_id").reset_index(drop=True)
    Y = np.full((len(v), K), np.nan)
    for k, t in enumerate(TARGETS):
        y = v[t].values.astype(float)
        Y[:, k] = np.where(y > 0, np.log(np.where(y > 0, y, 1.0)), np.nan)
    idx = {vid: i for i, vid in enumerate(v["visit_id"])}
    X = np.zeros((len(v), JMAX, len(XCOLS))); Q = np.zeros((len(v), JMAX, len(QCOLS)))
    DT = np.zeros((len(v), JMAX)); M = np.zeros((len(v), JMAX), bool)
    for vid, g in pairs.groupby("visit_id"):
        i, n = idx[vid], len(g)
        X[i, :n], Q[i, :n], DT[i, :n], M[i, :n] = g[XCOLS].values, g[QCOLS].values, g["dt_days"].values, True
    return v, Y, X, Q, DT, M


def variogram_fit(v: pd.DataFrame, Yz: np.ndarray, train: np.ndarray):
    """OU drift (a, l) per target from repeat in-situ visits of training stations. Standardised units."""
    a, ell = np.zeros(K), np.full(K, 10.0)
    tday = v["sample_time"].values.astype("datetime64[s]").astype(float) / 86400.0
    edges = np.array([0, 1.5, 3.5, 7.5, 14.5, 21.5, 35, 60])
    for k in range(K):
        lags, sq = [], []
        ok = train & ~np.isnan(Yz[:, k])
        for _, g in v[ok].groupby("station_id"):
            ii = g.index.values
            if len(ii) < 2:
                continue
            i, j = np.triu_indices(len(ii), 1)
            lags.append(np.abs(tday[ii][i] - tday[ii][j])); sq.append((Yz[ii, k][i] - Yz[ii, k][j]) ** 2)
        if not lags:
            continue
        lags, sq = np.concatenate(lags), np.concatenate(sq)
        h, g_, w = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (lags > lo) & (lags <= hi)
            if m.sum() >= 10:
                h.append(lags[m].mean()); g_.append(0.5 * sq[m].mean()); w.append(m.sum())
        if len(h) < 3:
            continue
        try:
            p, _ = curve_fit(lambda x, n0, aa, ll: n0 + aa * (1 - np.exp(-x / ll)), h, g_, p0=[0.01, 0.1, 10.0],
                             sigma=1 / np.sqrt(w), bounds=([0, 0, 0.5], [1, 0.95, 120]))
            a[k], ell[k] = p[1], p[2]
        except Exception:
            pass
    return a, ell


# ---------------------------------------------------------------- model
class Retrieval(nn.Module):
    def __init__(self, nx, nq, hidden, var_mode, drift, a0, l0, components=1):
        super().__init__()
        self.var_mode, self.drift, self.C, self.warm = var_mode, drift, components, True
        self.trunk = nn.Sequential(nn.Linear(nx, hidden), nn.SiLU(), nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.SiLU())
        self.mu = nn.Linear(hidden, K * components)
        self.var = nn.Sequential(nn.Linear(hidden + nq, hidden), nn.SiLU(), nn.Linear(hidden, K * components))
        self.const = nn.Parameter(torch.zeros(K))
        nn.init.zeros_(self.var[-1].weight); nn.init.zeros_(self.var[-1].bias)
        self.logit_w = nn.Linear(hidden, K * components)
        a0 = np.clip(a0, 1e-3, 0.95)
        self.a_raw = nn.Parameter(torch.tensor(np.log(a0 / (1 - a0))), requires_grad=(drift == "learn"))
        self.l_raw = nn.Parameter(torch.tensor(np.log(np.maximum(l0 - 0.25, 0.05))), requires_grad=(drift == "learn"))

    def drift_params(self):
        if self.drift == "none":
            return torch.zeros(K, device=self.const.device), torch.ones(K, device=self.const.device)
        return torch.sigmoid(self.a_raw), torch.exp(self.l_raw) + 0.25

    def heads(self, x, q):
        h = self.trunk(x)
        mu = self.mu(h)
        if self.var_mode == "xq" and not self.warm:  # variance head is a correction on top of the constant level
            raw = self.const.expand_as(mu) + self.var(torch.cat([h, q], -1))
        else:
            raw = self.const.expand_as(mu)
        return mu, nn.functional.softplus(raw) + 1e-3, h


def gp_predict(mu, R, dt, mask, a, ell):
    """Posterior of z(t_visit) given retrievals mu_j (noise R_j) at offsets dt_j. Prior N(0, 1), C(h) = (1-a) + a exp(-h/l)."""
    B, J, _ = mu.shape
    b = 1 - a
    td = (dt[:, :, None] - dt[:, None, :]).abs()[:, None]
    KJ = b[None, :, None, None] + a[None, :, None, None] * torch.exp(-td / ell[None, :, None, None])
    kv = b[None, :, None] + a[None, :, None] * torch.exp(-dt.abs()[:, None, :] / ell[None, :, None])
    m = mask[:, None, :]
    kv = kv * m
    eye = torch.eye(J, dtype=torch.bool, device=mu.device)[None, None]
    A = KJ + torch.diag_embed(torch.where(m, R.permute(0, 2, 1), torch.ones((), device=mu.device)))
    A = torch.where((m[..., :, None] & m[..., None, :]) | eye, A, torch.zeros((), device=mu.device))
    rhs = torch.stack([mu.permute(0, 2, 1) * m, kv], -1)
    sol = torch.linalg.solve(A, rhs)
    mean = (kv * sol[..., 0]).sum(-1)
    var = (1 - (kv * sol[..., 1]).sum(-1)).clamp_min(1e-4)
    return mean, var


def nll_gauss(y, mean, var):
    ok = ~torch.isnan(y)
    y0 = torch.where(ok, y, torch.zeros((), device=y.device))
    l = 0.5 * (torch.log(var) + (y0 - mean) ** 2 / var)
    per_t = (l * ok).sum(0) / ok.sum(0).clamp_min(1)
    return per_t[ok.any(0)].mean()


def fit_gp(cfg, hp, D, tr, va, seed, a0, l0, max_epochs=400, patience=40):
    torch.manual_seed(seed); np.random.seed(seed)
    X, Q, DT, M, Y = D
    model = Retrieval(X.shape[-1], Q.shape[-1], hp["hidden"], cfg["var"], cfg["drift"], a0, l0).to(DEV)
    drift = [model.a_raw, model.l_raw]  # two scalars per target: larger step, no shrinkage towards a=0.5, l=1.25 d
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if all(p is not d for d in drift)]},
                             {"params": drift, "lr": 3e-2, "weight_decay": 0.0}], lr=3e-3, weight_decay=hp["wd"])

    def forward(ix):
        mu, R, _ = model.heads(X[ix], Q[ix])
        a, ell = model.drift_params()
        return gp_predict(mu, R, DT[ix], M[ix], a, ell)

    # Two phases with one likelihood. Phase 1 fits the mean with a constant retrieval variance;
    # phase 2 frees the quality-dependent variance. Fitting both from scratch lets the variance
    # absorb the error before the mean is learned (Seitzer et al., 2022). Phase 2 is kept only if
    # it lowers the validation likelihood.
    best, state = np.inf, None
    for warm in ([True, False] if cfg["var"] == "xq" else [True]):
        model.warm, bad = warm, 0
        if state is not None:
            model.load_state_dict(state)
        for _ in range(max_epochs):
            model.train(); opt.zero_grad()
            loss = nll_gauss(Y[tr], *forward(tr)); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            model.eval()
            with torch.no_grad():
                lv = nll_gauss(Y[va], *forward(va)).item()
            if lv < best - 1e-4:
                best, bad, state = lv, 0, {k: v.clone() for k, v in model.state_dict().items()}
                best_warm = warm
            else:
                bad += 1
                if bad >= patience:
                    break
    model.warm = best_warm
    model.load_state_dict(state); model.eval()
    return model, best, forward


def restrict(M, DT, tau, nearest=True):
    """Hard tolerance |dt| <= tau: the nearest acquisition only, or all of them."""
    adt = np.where(M, np.abs(DT), np.inf)
    if not nearest:
        return adt <= tau
    j = adt.argmin(1)
    out = np.zeros_like(M)
    keep = adt[np.arange(len(M)), j] <= tau
    out[np.arange(len(M))[keep], j[keep]] = True
    return out


MODELS = {
    "M1_tau1": {"tau": 1, "var": "xq", "drift": "none"}, "M1_tau3": {"tau": 3, "var": "xq", "drift": "none"},
    "M1_tau5": {"tau": 5, "var": "xq", "drift": "none"}, "M1_tau7": {"tau": 7, "var": "xq", "drift": "none"},
    "M2_const": {"tau": None, "var": "const", "drift": "none"},
    "M3_quality": {"tau": None, "var": "xq", "drift": "none"},
    "M4_full": {"tau": None, "var": "xq", "drift": "learn"},
    "M4_plug": {"tau": None, "var": "xq", "drift": "plug"},
}


# ---------------------------------------------------------------- MDN baseline (nearest acquisition, 3 components)
class MDN(nn.Module):
    def __init__(self, nin, hidden, C=3):
        super().__init__()
        self.C = C
        self.net = nn.Sequential(nn.Linear(nin, hidden), nn.SiLU(), nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3 * K * C))

    def forward(self, x):
        o = self.net(x).view(-1, K, self.C, 3)
        return torch.log_softmax(o[..., 0], -1), o[..., 1], nn.functional.softplus(o[..., 2]) + 1e-2


def fit_mdn(hp, F, Y, tr, va, seed, max_epochs=400, patience=40):
    torch.manual_seed(seed)
    model = MDN(F.shape[1], hp["hidden"]).to(DEV); opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=hp["wd"])

    def loss_fn(ix):
        lw, mu, sd = model(F[ix]); y = Y[ix]; ok = ~torch.isnan(y)
        y0 = torch.where(ok, y, torch.zeros((), device=y.device))[..., None]
        lp = torch.logsumexp(lw - torch.log(sd) - 0.5 * ((y0 - mu) / sd) ** 2, -1)
        per_t = -(lp * ok).sum(0) / ok.sum(0).clamp_min(1)
        return per_t[ok.any(0)].mean()

    best, state, bad = np.inf, None, 0
    for _ in range(max_epochs):
        model.train(); opt.zero_grad(); l = loss_fn(tr); l.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            lv = loss_fn(va).item()
        if lv < best - 1e-4:
            best, bad, state = lv, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state); model.eval()
    return model, best


# ---------------------------------------------------------------- folds and tuned tree baselines
def get_folds(v, protocol):
    """Fold id per visit and the list of test folds. 'time': test 2024, validate Oct-Dec 2023, train before."""
    if protocol == "time":
        t = pd.to_datetime(v["sample_time"])
        return np.where(t.dt.year == 2024, 0, np.where(t.dt.month >= 10, 1, 2)), [0]
    if protocol in ("y25", "new25"):  # 2025 confirmation (FIXES.md, attempt 21); -1 = row not used
        t = pd.to_datetime(v["sample_time"]); y25, new = (t.dt.year == 2025).values, v["fold_isnew"].values == 1
        if protocol == "y25":  # stations seen: the time hold-out moved one year on
            return np.where(new, -1, np.where(y25, 0, np.where((t.dt.year == 2024) & (t.dt.month >= 10), 1, 2))), [0]
        return np.where(new, np.where(y25, 0, -1), np.where(y25, -1, np.where(v["fold_spatial"] == 1, 1, 2))), [0]  # stations unseen
    return v[f"fold_{protocol}"].values, list(range(5))


BGRID = {"B_rf": [{"min_samples_leaf": l, "max_features": m} for l in (3, 10) for m in (1.0, 0.33)],
         "B_gbm": [{"learning_rate": lr, "max_leaf_nodes": n} for lr in (0.05, 0.1) for n in (7, 31)]}


def make_base(name, hp, s):
    if name == "B_rf":
        return RandomForestRegressor(300, n_jobs=-1, random_state=s, **hp)
    return HistGradientBoostingRegressor(max_iter=300, early_stopping=True, random_state=s, **hp)


def pick_base(name, Ftr, ytr, Fva, yva):
    """Same budget as the fused models: 4 settings, chosen on the validation fold."""
    if len(yva) < 5:
        return BGRID[name][0]
    return min(BGRID[name], key=lambda hp: np.mean((make_base(name, hp, 0).fit(Ftr, ytr).predict(Fva) - yva) ** 2))


# ---------------------------------------------------------------- run
def recal_scale(y, mean, sd):
    """One variance scale per target from validation residuals (NLL-optimal for a Gaussian)."""
    s = np.ones(K)
    for k in range(K):
        ok = ~np.isnan(y[:, k])
        if ok.sum() >= 10:
            s[k] = np.sqrt(np.mean(((y[ok, k] - mean[ok, k]) / sd[ok, k]) ** 2))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="spatial", choices=["spatial", "station", "time", "basin", "y25", "new25"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--window", type=int, default=7)
    args = ap.parse_args()
    sfx = "" if args.window == 7 else f"_w{args.window}"
    res_dir = OUT / "results" / (args.protocol + sfx); res_dir.mkdir(parents=True, exist_ok=True)
    v, Ylog, X, Q, DT, M = load(sfx)
    if sfx:  # window sweep: all acquisitions within tau, no drift; the widest one is M3_quality
        for m in ["M1_tau1", "M1_tau3", "M1_tau5"]:
            MODELS.pop(m)
        for tau in [1, 3, 5, 7, 14, 21]:
            if tau < args.window:
                MODELS[f"W_tau{tau:02d}"] = {"tau": tau, "var": "xq", "drift": "none", "all": True}
    embed = os.environ.get("EMBED", "")  # image features for every learned model, as in the proposed one (attempt 23)
    tag = ("_img" if embed else "") + ("_scr" if os.environ.get("SCREEN", "") == "1" else "")  # separate caches and outputs: the runs without images are kept
    if embed:
        from sklearn.decomposition import PCA
        from fm3_baselines import NPC, pair_embeddings
        E = pair_embeddings(v, DT, embed)
        assert E.shape[:2] == M.shape and np.isfinite(E[M]).all(), "a pair has no embedding"
    X0 = X
    if os.environ.get("CK5_FUSION_ONLY", "") == "1":  # revision plan C: no window sweep
        for m in [m for m in MODELS if m not in ("M2_const", "M3_quality", "M4_full", "M4_plug")]:
            MODELS.pop(m)
    fold, runs = get_folds(v, args.protocol)
    grid = GRID[:1] if args.quick else GRID
    seeds = list(range(1 if args.quick else args.seeds))
    rows, prm, t0 = [], [], time.time()

    def emit(model, seed, te, mean, sd, sd_cal, mu_y, sd_y, extra=None):
        for k, t in enumerate(TARGETS):
            ok = ~np.isnan(Ylog[te, k])
            d = pd.DataFrame({"model": model, "seed": seed, "visit_id": v["visit_id"].values[te][ok], "target": t,
                              "y": Ylog[te, k][ok], "mean": mean[ok, k] * sd_y[k] + mu_y[k],
                              "sd_raw": sd[ok, k] * sd_y[k], "sd": sd_cal[ok, k] * sd_y[k]})
            if extra is not None:
                d["mix"] = [json.dumps(e) for e in extra[k][ok]]
            rows.append(d)

    for f in runs:
        # resumable: a finished fold is cached, so a killed run restarts at the fold it was in
        cp, cq, n0, p0 = res_dir / f"fold{f}_pred{tag}.csv", res_dir / f"fold{f}_params{tag}.csv", len(rows), len(prm)
        if cp.exists() and cq.exists() and not args.quick:
            rows.append(pd.read_csv(cp)); prm.extend(pd.read_csv(cq).to_dict("records") if cq.stat().st_size > 5 else [])
            print(f"fold {f} loaded from cache", flush=True); continue
        te = np.where(fold == f)[0]; va = np.where(fold == (f + 1) % 5)[0]
        tr = np.where((fold != f) & (fold != (f + 1) % 5) & (fold >= 0))[0]
        mu_y, sd_y = np.nanmean(Ylog[tr], 0), np.nanstd(Ylog[tr], 0)
        sd_y = np.where(np.isnan(sd_y) | (sd_y == 0), 1.0, sd_y); mu_y = np.nan_to_num(mu_y)
        Yz = (Ylog - mu_y) / sd_y
        flat = M[tr]
        if embed:  # components fitted on the training pairs of this fold, then standardised with the spectrum below
            pca = PCA(NPC, random_state=0).fit(E[tr][flat]); Z = np.zeros(M.shape + (NPC,)); Z[M] = pca.transform(E[M])
            X = np.concatenate([X0, Z], -1)
        mx, sx = X[tr][flat].mean(0), X[tr][flat].std(0) + 1e-9
        mq, sq = Q[tr][flat].mean(0), Q[tr][flat].std(0) + 1e-9
        Xz, Qz = np.clip((X - mx) / sx, -6, 6) * M[..., None], np.clip((Q - mq) / sq, -6, 6) * M[..., None]
        a_plug, l_plug = variogram_fit(v, Yz, np.isin(np.arange(len(v)), tr))
        Yt = torch.tensor(Yz, device=DEV)

        # M0: prior only
        one = np.ones((len(te), K))
        s0 = recal_scale(Yz[va], np.zeros((len(va), K)), np.ones((len(va), K)))
        emit("M0_climatology", 0, te, 0 * one, one, one * s0, mu_y, sd_y)

        vrows = []  # validation likelihood of every fusion fit: the variant is chosen on it (revision plan C)
        for name, cfg in MODELS.items():
            Mm = restrict(M, DT, cfg["tau"], not cfg.get("all")) if cfg["tau"] else M
            D = tuple(torch.tensor(x, device=DEV) for x in (Xz, Qz, DT, Mm)) + (Yt,)
            a0 = a_plug if cfg["drift"] == "plug" else np.full(K, 0.1)
            l0 = l_plug if cfg["drift"] == "plug" else np.full(K, 7.0)
            hp = min(grid, key=lambda h: fit_gp(cfg, h, D, tr, va, 0, a0, l0)[1]) if len(grid) > 1 else grid[0]
            for s in seeds:
                model, vloss, fwd = fit_gp(cfg, hp, D, tr, va, s, a0, l0)
                vrows.append({"model": name, "fold": f, "seed": s, "val_nll": float(vloss)})
                with torch.no_grad():
                    mv, vv = fwd(va); mt, vt = fwd(te); a, ell = model.drift_params()
                mv, vv, mt, vt, a, ell = (x.cpu() for x in (mv, vv, mt, vt, a, ell))
                sc = recal_scale(Yz[va], mv.numpy(), vv.sqrt().numpy())
                emit(name, s, te, mt.numpy(), vt.sqrt().numpy(), vt.sqrt().numpy() * sc, mu_y, sd_y)
                if cfg["drift"] != "none":
                    for k, t in enumerate(TARGETS):
                        prm.append({"model": name, "fold": f, "seed": s, "target": t, "a": float(a[k]), "ell_days": float(ell[k]),
                                    "a_variogram": float(a_plug[k]), "ell_variogram": float(l_plug[k])})
            print(f"fold {f} {name} hp={hp} t={time.time() - t0:.0f}s", flush=True)

        # external baselines: nearest acquisition within 7 d, features = spectrum + quality + |dt|
        j = np.where(M, np.abs(DT), np.inf).argmin(1); ar = np.arange(len(v))
        F = np.concatenate([Xz[ar, j], Qz[ar, j], (np.abs(DT[ar, j]) / 7.0)[:, None]], 1)
        Ft = torch.tensor(F, device=DEV)
        hp = min(grid, key=lambda h: fit_mdn(h, Ft, Yt, tr, va, 0)[1]) if len(grid) > 1 else grid[0]
        for s in seeds:
            mdn, _ = fit_mdn(hp, Ft, Yt, tr, va, s)
            with torch.no_grad():
                lw, mu, sd = [o.cpu().numpy() for o in mdn(Ft)]
            w = np.exp(lw); mean = (w * mu).sum(-1); var = (w * (sd ** 2 + mu ** 2)).sum(-1) - mean ** 2
            sc = recal_scale(Yz[va], mean[va], np.sqrt(var[va]))
            # mixture kept for exact CRPS / PIT; recalibration widens every component about the mixture mean
            extra = []
            for k in range(K):
                mu_c = mean[te, k][:, None] + (mu[te, k] - mean[te, k][:, None]) * sc[k]
                extra.append(np.array([{"w": w[te, k][i].round(5).tolist(), "mu": (mu_c[i] * sd_y[k] + mu_y[k]).round(5).tolist(),
                                        "sd": (sd[te, k][i] * sc[k] * sd_y[k]).round(5).tolist()} for i in range(len(te))], dtype=object))
            emit("B_MDN", s, te, mean[te], np.sqrt(var[te]), np.sqrt(var[te]) * sc, mu_y, sd_y, extra)
        for name in ["B_ridge", "B_rf", "B_gbm"]:
            mean = {s: np.zeros((len(v), K)) for s in (seeds if name != "B_ridge" else [0])}
            for k in range(K):
                ok, okv = tr[~np.isnan(Yz[tr, k])], va[~np.isnan(Yz[va, k])]
                if len(ok) < 20:
                    continue
                hp = pick_base(name, F[ok], Yz[ok, k], F[okv], Yz[okv, k]) if name != "B_ridge" else None
                for s in mean:
                    est = RidgeCV(alphas=np.logspace(-2, 3, 12)) if name == "B_ridge" else make_base(name, hp, s)
                    mean[s][:, k] = est.fit(F[ok], Yz[ok, k]).predict(F)
            for s, m_ in mean.items():
                sc = recal_scale(Yz[va], m_[va], np.ones((len(va), K)))  # constant sd = validation RMSE
                emit(name, s, te, m_[te], np.full((len(te), K), np.nan), np.ones((len(te), K)) * sc, mu_y, sd_y)
        try:
            from ngboost import NGBRegressor
            from ngboost.distns import Normal
            for s in seeds[:1]:
                mean, sd = np.zeros((len(v), K)), np.ones((len(v), K))
                for k in range(K):
                    ok, okv = tr[~np.isnan(Yz[tr, k])], va[~np.isnan(Yz[va, k])]
                    if len(ok) >= 20 and len(okv) >= 5:
                        best = np.inf  # 4 settings on validation NLL; deterministic given the seed, so one seed
                        for lr in (0.03, 0.1):
                            for depth in (2, 4):
                                ngb = NGBRegressor(Dist=Normal, Base=DecisionTreeRegressor(criterion="friedman_mse", max_depth=depth),
                                                   n_estimators=400, learning_rate=lr, verbose=False, random_state=s)
                                ngb.fit(F[ok], Yz[ok, k], X_val=F[okv], Y_val=Yz[okv, k], early_stopping_rounds=40)
                                nll = -ngb.pred_dist(F[okv]).logpdf(Yz[okv, k]).mean()
                                if nll < best:
                                    d = ngb.pred_dist(F); best, mean[:, k], sd[:, k] = nll, d.loc, d.scale
                sc = recal_scale(Yz[va], mean[va], sd[va])
                emit("B_ngboost", s, te, mean[te], sd[te], sd[te] * sc, mu_y, sd_y)
        except Exception as exc:
            print("ngboost skipped:", repr(exc))
        if not args.quick:
            pd.DataFrame(vrows).to_csv(res_dir / f"fold{f}_val{tag}.csv", index=False)
            pd.DataFrame(prm[p0:]).to_csv(cq, index=False); pd.concat(rows[n0:], ignore_index=True).to_csv(cp, index=False)
        print(f"fold {f} done t={time.time() - t0:.0f}s", flush=True)

    pred = pd.concat(rows, ignore_index=True)
    pred.to_csv(res_dir / f"predictions{tag}.csv", index=False)
    pd.DataFrame(prm).to_csv(res_dir / f"params{tag}.csv", index=False)
    (OUT / f"checkpoints/ck5_{args.protocol}{sfx}{tag}.json").write_text(json.dumps({
        "protocol": args.protocol, "visits": int(len(v)), "stations": int(v["station_id"].nunique()),
        "models": sorted(pred["model"].unique()), "seeds": len(seeds), "grid": grid, "quick": args.quick,
        "labelled_test_records": pred[pred.model == "M0_climatology"].groupby("target").size().to_dict()}, indent=2))
    print("done", len(pred), "rows")


if __name__ == "__main__":
    main()
