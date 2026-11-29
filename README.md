# SLATE: Site-Level And Temporal Estimation of inland water quality from Sentinel-2 time series

Code, station list, folds, per-record predictions and score tables for SLATE, a two-level probabilistic model that
estimates seven water quality quantities (turbidity, suspended solids, colour, chlorophyll-a, total nitrogen, total
phosphorus, conductivity) at a site from all Sentinel-2 acquisitions of it. The manuscript is in preparation; this
repository is private until it is submitted.

No in-situ value is a model input. Inputs are satellite pixels, acquisition geometry and date.

## Contents

| Path | What it is |
|---|---|
| `src/` | The stages of the pipeline behind the paper, as Python scripts. Each script's docstring gives its inputs, outputs and usage. |
| `data/folds_2023_2024.csv` | The 589 stations of 2023-2024 with coordinates, spatial block, river basin, and the fold of each protocol. |
| `data/folds_2025.csv` | The same for the records of 2025, including the new stations. |
| `data/insitu_visits_*.csv` | Sampling visits with the seven targets (surface layer, replicates averaged). |
| `predictions/<protocol>/` | Per-record predictions of every row of the paper, five seeds each. |
| `results/plan_*.csv` | The score tables behind the tables and figures of the paper. |
| `requirements.txt` | Package versions used (Python 3.12). |

Protocols: `spatial` (spatial blocks at least 20 km apart), `basin` (river basins), `station` (station groups),
`time` (time hold-out, test year 2024), `new25` (stations outside the dataset, sampled in 2025).

## Predictions

Four gzip-compressed CSV files per protocol:

| File | Models |
|---|---|
| `slate_and_nested.csv.gz` | SLATE (`T7_twolevel_auto`) and the five nested models (`T0`, `T1`, `T2`, `T5`, `T6`). |
| `ablations.csv.gz` | SLATE with one design choice changed (`A_no_images`, `A_nowater`, `A_visit30`, `A_season`, `A_absloss`, `A_noprec`, `A_noland`). |
| `baselines_neural.csv.gz` | Gaussian-process fusion (`GP_fusion`, the variant chosen on validation, named in `gp_fusion_variant.txt`), mixture density network, nearest-image boosting and its variants, climatology. |
| `baselines_trees_and_references.csv.gz` | Pooled and station-wide boosting and forests, and the references built from in-situ values (`REF_*`). |

Columns: `model`, `seed`, `visit_id`, `target`, `y` (observed), `mean` and `sd` (predictive mean and standard
deviation), and for the mixture density network `mix` (weights, means and standard deviations of its components).
`y`, `mean` and `sd` are in natural-log units of the concentration. Values are rounded to five significant digits.
`visit_id` joins to `data/insitu_visits_*.csv`, and `station_id` there joins to the folds.

Example: macro CRPS of SLATE under spatial blocks (0.417 in the paper).

```python
import numpy as np, pandas as pd
from scipy.stats import norm
d = pd.read_csv("predictions/spatial/slate_and_nested.csv.gz").query("model == 'T7_twolevel_auto'")
z = (d.y - d["mean"]) / d.sd
d["crps"] = d.sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
print(d.groupby(["seed", "target"]).crps.mean().groupby("target").mean().mean())
```

## Running the pipeline

Scripts read and write under the folder named by the environment variable `MTSPECT_OUT` (`data/` and `results/`
inside it). The satellite windows, image chips and embeddings are not in this repository (about 14 GB); they are
rebuilt from the public archives by the first stages.

1. In-situ data and folds: `ck1b_fetch_syke.py`, `ck1c_insitu_ext.py`, `ck4_folds.py`; records of 2025: `cf1_confirm_data.py`.
2. Sentinel-2 windows and visit-acquisition pairs: `ck2_fetch_s2.py`, `ck3_pairs.py`.
3. Image chips and frozen-encoder embeddings: `fm1_fetch_chips.py`, `fm2_embed.py`, `merge_emb.py`.
4. Models: `ck5c_twolevel.py` (SLATE, nested models, ablations), `ck5b_pooled_baselines.py`, `ck5_experiments.py`
   (neural baselines and Gaussian-process fusion), `ref_insitu.py` (references built from in-situ values).
   `ex1_candidates.py` and `fm3_baselines.py` hold functions these scripts import.
5. Validation check of the image components: `val_ci.py`.
6. Scores: `score_plan.py` (uses `ck6_report.py`); retrieval correlations: `s4_retrieval.py`.
7. Tables and figures: `ck9_tables.py`, `ck8_figures.py`, `ck8b_examples.py`, `ck8e_framework.py` (uses `ck8d_real_figs.py`).

Model, feature and hyperparameter choices are made on validation folds only.

## Data sources

- In-situ measurements: open surface water quality data of the Finnish Environment Institute (SYKE), licensed CC BY 4.0.
- Sentinel-2 Level-2A: European Union Copernicus programme, read from the Microsoft Planetary Computer archive.
- Image encoder: ViT-S/16 pretrained on SSL4EO-S12, loaded through TorchGeo.

## Licence and citation

To be added by the authors before the repository is made public.
