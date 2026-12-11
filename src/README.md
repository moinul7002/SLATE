# Code

Each script states its inputs, outputs and usage in its first lines. Run them from the repository root.

| Script | Purpose |
|---|---|
| `fetch_insitu.py` | Downloads the SYKE measurements of the seven quantities for 2023 and 2024. |
| `prepare_insitu.py` | Cleans them into one table of sampling visits and fixes the station set. |
| `fetch_sentinel2.py` | Downloads a 320 m Sentinel-2 Level-2A window for every acquisition within the given number of days of a visit. |
| `make_pairs.py` | Builds the table of visit-acquisition pairs (water spectrum, quality, bank reflectance). |
| `make_folds.py` | Assigns stations to spatial blocks, river basins and folds. |
| `fetch_chips.py` | Downloads a 2.24 km image chip per acquisition. |
| `embed_chips.py` | Embeds the chips with the frozen image encoder. |
| `data_2025.py` | Prepares the visits of 2025 and combines them with 2023 and 2024. |
| `merge_embeddings.py` | Joins the embeddings of both periods. |
| `common.py` | Shared definitions (quantities, bands, model inputs, folds, retrieval estimator). |
| `slate.py` | **SLATE**. Trains and applies the model under one protocol and writes per-record predictions. |
| `retrieval_skill.py` | Correlation of the retrieval with the in-situ value between and within stations. |
| `evaluate.py` | Scores from predictions. Without arguments it checks `results/` against `predictions/`. |

## Working folders

The scripts read and write under one dataset folder, named by the environment variable `SLATE_OUT`
(default `work/2023_2024`). Each dataset folder holds `data/`, `results/` and `checkpoints/`. The folder `work/` is
not tracked by git.

| Folder | Content |
|---|---|
| `work/2023_2024` | The dataset of 2023 and 2024 (protocols `spatial`, `basin`, `station`, `time`). |
| `work/2025` | The visits of 2025 and their acquisitions. |
| `work/combined` | Both together (protocol `new25`). |

The examples below set variables in the bash form `NAME=value command`. In the Windows command prompt use
`set NAME=value` on a line before the command.

## Dataset of 2023 and 2024

```bash
python src/fetch_insitu.py
python src/prepare_insitu.py
python src/fetch_sentinel2.py --window 90      # resumable, repeat until no station is left
python src/make_pairs.py --window 90
python src/make_pairs.py --window 30
python src/make_folds.py
python src/fetch_chips.py                      # resumable
python src/embed_chips.py
```

`data/insitu_visits_2023_2024.csv` and `data/folds_2023_2024.csv` are the outputs of `prepare_insitu.py` and
`make_folds.py` used in the manuscript. Copy them to `work/2023_2024/data/insitu_visits.csv` and
`work/2023_2024/data/folds.csv` to skip the in-situ download and to use exactly the same folds.

## SLATE

```bash
python src/slate.py --protocol spatial         # also basin, station, time
python src/evaluate.py work/2023_2024/results/spatial_w30/predictions_slate.csv work/2023_2024/data/insitu_visits.csv
```

`slate.py` writes `results/<protocol>_w30/predictions_slate.csv` (model, seed, visit, quantity, observed value,
predictive mean and standard deviation in natural-log units) and `slate_choices.csv` (the choices made on the
validation fold). SLATE is the model `T7_twolevel_auto`. The same file holds the nested models that the ablation of
the manuscript reports (see `predictions/README.md`).

| Variable | Effect |
|---|---|
| `EMBED=none` | SLATE without image features (the default is `vit_w`). |
| `VARIANT=...` | SLATE with one component changed, one of `visit30`, `nowater`, `season`, `absloss`, `noprec`, `noland`. |
| `SCREEN=1` | Uses clear acquisitions only. |

A run with one of these variables writes its own prediction file and leaves `predictions_slate.csv` untouched.

## New stations of 2025

```bash
python src/data_2025.py insitu
SLATE_OUT=work/2025 SLATE_S2_RANGE=2024-09-25/2026-04-05 python src/fetch_sentinel2.py --window 90
SLATE_OUT=work/2025 python src/make_pairs.py --window 90
SLATE_OUT=work/2025 python src/make_pairs.py --window 30
python src/data_2025.py combine
SLATE_OUT=work/combined python src/make_folds.py
python src/data_2025.py mark
cp work/combined/data/folds.csv work/2025/data/folds.csv
SLATE_OUT=work/2025 python src/fetch_chips.py
SLATE_OUT=work/2025 python src/embed_chips.py
python src/merge_embeddings.py
SLATE_OUT=work/combined python src/slate.py --protocol new25
```

## Retrieval between and within stations

```bash
python src/retrieval_skill.py --protocol spatial
```

It writes `results/retrieval_between_within_spatial.csv`, the correlation of the retrieval with the in-situ value
between station means and within stations.
