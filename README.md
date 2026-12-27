# Duration of groundwater declines

Code and derived result tables for

> **Most groundwater declines end within a decade, but the longest outlast ordinary fluctuation and cost more than wet years return**

Each sustained decline of the water table in a well is treated as an event with a beginning, a duration and, if monitoring continued long enough, an end. The code builds these events from annual levels, describes how long they last and what follows them, compares both with synthetic series that fluctuate like the wells but have no trend, forecasts when declines will end, estimates how much a wetter year raises the chance that they end and lifts the water level, and derives lower bounds on the remaining duration.

## Data

The source data are not redistributed here. Download them from the original repositories.

| Source | Used for | Folder |
|---|---|---|
| Jasechko et al. (2023), https://doi.org/10.5281/zenodo.10003697 | annual groundwater levels and aquifer boundaries (training panel) | `data_jasechko2023/` |
| Bäthge et al. (2026), GROW 1.0, https://doi.org/10.5281/zenodo.15149480 | external countries, GPCC and ERA5 climate | passed as arguments to `25_grow_extract.py` |
| CRU TS 4.08, https://crudata.uea.ac.uk/cru/data/hrg/ | monthly precipitation and potential evapotranspiration | passed as arguments to `13_extract_climate.py` |
| Natural Earth 1:50m countries and state lines | state outlines and map background | `data_external/NaturalEarth_50m/` |

## Run order

Python 3.12 with the packages in `requirements.txt`. Run from the repository root. Intermediate files are written to `data_cache/` (training panel) and `data_cache_ext/` (external countries, `W17_CACHE=data_cache_ext`).

| Step | Script | Content |
|---|---|---|
| 1 | `00_build_wells_meta.py`, `00b_duplicates_regions.py`, `01_build_panel.py`, `03_build_landmarks.py` | well inventory, removal of wells held twice, regions by location, trends, declines, forecast years |
| 2 | `13_extract_climate.py`, `climate_utils.py`, `25_grow_extract.py`, `26_external_panel.py` | climate anomalies, external wells |
| 3 | `02_descriptives_attrition.py`, `02b`–`02e`, `01b_threshold_sensitivity.py`, `27_external_descriptives.py`, `17_typology_phase_tables.py`, `30_figure_tables.py`, `31_trend_free_series.py`, `33_definition_checks.py`, `37_trend_free_definitions.py`, `38_depth_within_regions.py`, `39_trend_free_checks.py`, `43_random_walk_trend.py` | durations, sensitivity to the definition, trend-free series, what follows a reversal, rate against persistence |
| 4 | `06_forward_and_transfer.py`, `20_formal_model_runs.py` (`PARTS=forward,transfer`, `native`, `confwd`, `snapshot`), `05_survival_models.py`, `22_seed_repeats.py` | hazard model, baselines and other survival learners in later years, withheld regions and new places |
| 5 | `04_benchmark_20models.py`, `04b_stacking_topsis.py`, `04c_stacking_forward.py`, `08_snapshot_and_shap.py` | 20 classifiers and their stacked combinations, feature attribution |
| 6 | `15_causal_wet_year.py` (`SPEC=yfdecade` main; `yearfold`, `decade`, `year`), `15c`, `15d`, `29_wet_year_replication.py`, `32_wet_year_levels.py`, `34_level_response_checks.py`, `40_weather_and_trend_response.py`, `42_level_response_groups.py` | effect of a wet year on reversals and on the water level, checks, alternative climate record, external countries |
| 7 | `07_conformal_bounds.py`, `24_outlook_sensitivity.py`, `28_external_forecast.py`, `41_bound_coverage_by_length.py` | lower bounds and their coverage, current declines, external test |
| 8 | `35_figure_tables2.py`, `36_text_numbers.py`, `fig01_…`–`fig06_…`, `figS_…`, `figkit2.py`, `figart.py`, `export_subfigures.py`, `make_si_tables.py` | figures, single panels and supplementary tables |

## Contents

- `scripts/` analysis and figure code
- Figures 3, 4 and 5 can be redrawn from `results/` alone. The maps (Figs. 1, 2, 6 and S3) also need `data_external/basemap_lines_50m.npz`, which `16_convert_basemap.py` makes from the Natural Earth files. Figures 1 and 6 and most supplementary figures read well-level files that steps 1–7 rebuild from the source data.
- `results/` derived tables behind the figures and the numbers in the text. `outlook_wells_sites.csv` lists the outlook by station number; coordinates and depths can be joined from the source data by `StnID`, or the file can be rebuilt with step 7.
