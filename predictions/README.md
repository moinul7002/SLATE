# Predictions

One folder per hold-out protocol (`spatial`, `basin`, `station`, `time`, `new25`), two gzip-compressed CSV files each.

| File | Content |
|---|---|
| `slate_and_nested.csv.gz` | SLATE and the five nested models of the ablation. |
| `ablations.csv.gz` | SLATE with one component changed. |

## Columns

| Column | Meaning |
|---|---|
| `model` | Model identifier, see below. |
| `seed` | Random seed, 0 to 4. |
| `visit_id` | Test visit. It joins to `data/insitu_visits_2023_2025.csv`. |
| `target` | Quantity (`turbidity`, `tss`, `colour`, `chl_a`, `tn`, `tp`, `conductivity`). |
| `y` | Observed value. |
| `mean`, `sd` | Mean and standard deviation of the normal predictive distribution. |

`y`, `mean` and `sd` are in natural-log units of the concentration. Values are rounded to five significant digits.

## Model identifiers

| `model` | Row of the ablation table in the manuscript | How to produce it with `src/slate.py` |
|---|---|---|
| `T7_twolevel_auto` | **SLATE** | default run |
| `T6_twolevel_xt_xcal` | without retrieval-fit selection | default run |
| `T5_twolevel_xt` | and without the cross-fitted spread | default run |
| `T2_twolevel` | and without the cross-target level | default run |
| `T1_site_weighted` | and without the change-over-time term | default run |
| `T0_site_mean` | mean of the retrievals of a site | default run |
| `A_no_images` | no image features | `EMBED=none` |
| `A_nowater` | no water spectrum or image features | `VARIANT=nowater` |
| `A_visit30` | level from 30 days around the visit | `VARIANT=visit30` |
| `A_season` | change term from season only | `VARIANT=season` |
| `A_absloss` | absolute-error loss in the retrieval | `VARIANT=absloss` |
| `A_noprec` | equal weights for all acquisitions (supplement) | `VARIANT=noprec` |
| `A_noland` | no bank reflectance (supplement) | `VARIANT=noland` |

A run with `EMBED` or `VARIANT` writes all models. The rows `A_...` are the model `T7_twolevel_auto` of that run.
