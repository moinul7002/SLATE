# SLATE: Site-Level And Temporal Estimation of water quality from Sentinel-2 time series

Code, data tables, predictions and scores of SLATE, the method of the manuscript

> More Where Than When: Site-Level and Temporal Estimation (SLATE) of Water Quality in Unmonitored Lakes and Rivers
> from Sentinel-2 Time Series.

SLATE estimates seven water quality quantities (turbidity, suspended solids, colour, chlorophyll-a, total nitrogen,
total phosphorus, conductivity) at lakes and rivers without in-situ records. It uses every Sentinel-2 acquisition of
a site and returns a predictive distribution for each quantity. The study covers 589 stations of the Finnish national
monitoring network with 8,456 sampling visits in 2023 and 2024, and new stations sampled in 2025.

No in-situ value is a model input. The inputs are satellite pixels, acquisition geometry and date. Every model
choice is made on validation folds.

## The method in brief

| Step | What it does |
|---|---|
| Retrieval | Gradient boosting maps one acquisition to each quantity. Its inputs are the water spectrum, the quality of the acquisition, the reflectance of the bank and 32 components of a frozen image embedding. It is cross-fitted, so the later steps train on retrievals with out-of-sample error. |
| Site level | The retrievals of all acquisitions of a site are combined into one level (mean, precision-weighted mean or median). The level of one quantity may borrow the levels of the other six. |
| Change over time | A separate term, trained on the variation within stations only, moves the estimate of a visit away from the site level. |
| Spread | The predictive standard deviation comes from cross-fitted residuals of the training blocks and the validation fold. |
| Retrieval-fit selection | Cross-fitted or in-sample retrievals are chosen per fold, quantity and seed on the validation fold. |

`src/slate.py` implements these steps in one script.

## Contents

```
README.md
requirements.txt          package versions used (Python 3.12)
src/                      the method, from data download to scores        -> src/README.md
data/                     in-situ visits and the folds of every protocol  -> data/README.md
predictions/<protocol>/   per-record predictions, five seeds              -> predictions/README.md
results/                  score tables of the manuscript for SLATE        -> results/README.md
```

Sentinel-2 pixel windows, image chips and embeddings are not stored here (about 14 GB). The scripts in `src/` rebuild
them from the public archive.

## Hold-out protocols

| Name | Training and test data |
|---|---|
| `spatial` | Five folds of spatial blocks. Stations of different blocks are at least 20 km apart. |
| `basin` | Five folds of whole river basins. |
| `station` | Five folds of stations. |
| `time` | Training on 2023, test on 2024, same stations. |
| `new25` | Training on 2023 and 2024, test on stations outside the dataset that were sampled in 2025. |

## Quick start

```bash
pip install -r requirements.txt
python src/evaluate.py
```

`evaluate.py` recomputes the scores of SLATE from `predictions/` and checks them against `results/` (about one
minute). To read the predictions directly:

```python
import pandas as pd
d = pd.read_csv("predictions/spatial/slate_and_nested.csv.gz").query("model == 'T7_twolevel_auto'")  # SLATE
visits = pd.read_csv("data/insitu_visits_2023_2024.csv")
d = d.merge(visits[["visit_id", "station_id", "sample_time", "lat", "lon"]], on="visit_id")
```

`y`, `mean` and `sd` are in natural-log units of the concentration. To train and apply SLATE from the raw data, follow
`src/README.md`.

## Data sources

- In-situ measurements: open surface water quality data of the Finnish Environment Institute (SYKE), licensed CC BY 4.0.
- Sentinel-2 Level-2A: European Union Copernicus programme, read from the Microsoft Planetary Computer archive.
- Image encoder: ViT-S/16 pretrained on SSL4EO-S12, loaded through TorchGeo.

## Citation and licence

Please cite the manuscript named above. The full reference and the licence of the code are added by the authors on
publication.
