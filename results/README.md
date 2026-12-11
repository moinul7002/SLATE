# Results

Score tables of the manuscript for SLATE and its ablation variants. Every table has a column `protocol` and uses the
model identifiers of `predictions/README.md`. `python src/evaluate.py` recomputes the first three tables from
`predictions/` and checks that they agree.

| File | Content |
|---|---|
| `scores_macro.csv` | Scores per model, averaged over the quantities with at least 200 test records. |
| `scores_by_target.csv` | Scores per model and quantity. |
| `scores_station_level.csv` | Scores of station means (stations with at least three visits). |
| `scores_by_water_type.csv` | Scores per model, quantity and water type (lake or river). |
| `ablation_differences.csv` | Paired difference of each ablation variant to SLATE with a block-bootstrap 95% interval. |
| `retrieval_between_within.csv` | Correlation of the retrieval with the in-situ value between and within stations. |

## Columns

All scores are computed in natural-log units of the concentration unless a unit is named, and are means over five seeds.

| Column | Meaning |
|---|---|
| `crps` | Continuous ranked probability score. |
| `crpss_vs_clim` | CRPS skill score against the climatology of the manuscript. |
| `rmse_log`, `mae_log` | Root mean square error and mean absolute error. |
| `r2` | Coefficient of determination over all test records. |
| `r2_within` | Coefficient of determination of deviations from station means (stations with at least three visits). `r2_within_lo` and `r2_within_hi` bound its 95% interval. |
| `spearman` | Rank correlation of predictive mean and observation. |
| `nll` | Negative log-likelihood. |
| `cov10` to `cov90` | Share of observations inside the central predictive interval of that nominal level. |
| `ece` | Mean absolute difference between these shares and the nominal levels. |
| `sd_mean` | Mean predictive standard deviation. |
| `err_unc_spearman` | Rank correlation of absolute error and predictive standard deviation. |
| `mdsa_pct`, `bias_pct` | Median symmetric accuracy and median bias, percent. |
| `rmse_phys`, `median_obs_phys` | Root mean square error and median observation in the unit of the quantity. |
| `n`, `stations`, `var_y` | Test records, test stations and variance of the observations. |

`scores_by_water_type.csv` names the root mean square error in log units `rmse`. `scores_station_level.csv` adds `top20_precision`, the share of the stations predicted in the highest fifth that are
observed there, and `factor2`, the share of stations whose predicted mean is within a factor of two of the observed
mean.

In `ablation_differences.csv`, `d_crps` and `d_rmse` are the macro score of the variant minus that of SLATE on
identical records. A positive value means that SLATE has the lower error. `crps_lo` and `crps_hi` (and `rmse_lo`,
`rmse_hi`) bound the 95% interval of a paired bootstrap over spatial blocks (river basins under the protocol
`basin`), and `crps_p` and `rmse_p` are two-sided bootstrap p-values.

In `retrieval_between_within.csv`, `train_days` is the largest time difference between visit and acquisition among
the pairs that trained the retrieval. `corr_between` is the correlation between station means and `corr_within` the
correlation of deviations from them, each with a 95% interval from a bootstrap over stations.
