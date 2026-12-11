# Data

| File | Content |
|---|---|
| `insitu_visits_2023_2024.csv` | 8,456 sampling visits at 589 stations in 2023 and 2024. |
| `folds_2023_2024.csv` | The 589 stations with spatial block, river basin and the fold of each protocol. |
| `insitu_visits_2023_2025.csv` | The same visits together with the visits of 2025 (1,133 stations, 544 of them new). |
| `folds_2023_2025.csv` | Blocks, basins and folds of the 1,133 stations, used by the protocol `new25`. |
| `stations_initial.csv` | Stations of a preliminary download that are kept in the station set in any case. |

Source: open surface water quality data of the Finnish Environment Institute (SYKE), CC BY 4.0. One row of a visits
file is one sampling visit to a station (surface layer, replicates averaged, samples less than six hours apart merged).

## Columns of the visits files

| Column | Meaning |
|---|---|
| `visit_id` | Identifier of the visit. It joins to the prediction files. |
| `station_id` | SYKE site identifier. It joins to the folds files. |
| `sample_time` | Sampling time (UTC). |
| `turbidity` | Turbidity, FNU. |
| `tss` | Suspended solids, mg/l. |
| `colour` | Colour, mg Pt/l. |
| `chl_a` | Chlorophyll-a, µg/l. |
| `tn`, `tp` | Total nitrogen and total phosphorus, µg/l. |
| `conductivity` | Conductivity, mS/m. |
| `<quantity>_lt` | True when the value is flagged as below the quantification limit. The value is then the limit. |
| `depth_m` | Depth of the sample, m. |
| `lat`, `lon` | Station coordinates, WGS84. |
| `name`, `EnvironmentType`, `Municipal`, `LakeCode`, `Lake`, `WaterbasinCode`, `WaterbodyType`, `Depth_m` | Station metadata of SYKE. `EnvironmentType` is the water type (lake, river, stream, ditch and others). |
| `in_first_dataset` | True when the station is listed in `stations_initial.csv`. |
| `in_ext`, `is_new` | Only in the file with 2025. `in_ext` is filled for the visits of 2025 and true when the station is among the 589 stations of 2023 and 2024. `is_new` is true for the other stations. |

An empty cell means that the quantity was not measured at that visit.

## Columns of the folds files

| Column | Meaning |
|---|---|
| `station_id`, `lat`, `lon` | Station and coordinates. |
| `block` | Spatial block. Stations of different blocks are at least 20 km apart. |
| `fold_spatial` | Fold (0 to 4) of the block, protocol `spatial`. |
| `fold_station` | Fold of the station, protocol `station`. |
| `basin`, `fold_basin` | Main river basin and its fold, protocol `basin`. |
| `fold_isnew` | Only in the file with 2025. 1 for a station outside the dataset of 2023 and 2024. |

In every protocol with five folds, fold `f` is the test fold, fold `f + 1` (modulo 5) the validation fold and the
remaining three are training folds. The protocol `time` trains on visits before October 2023, validates on October to
December 2023 and tests on 2024. The protocol `new25` trains on the visits of 2023 and 2024 of four spatial folds,
validates on the fifth and tests on the 2025 visits of the new stations.
