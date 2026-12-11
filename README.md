# Weather forecast errors and offshore wind generation forecasts

Reproducible upstream weather analysis presented in the November 9 Coreso update: slides **110–113** and appendix **123–128**. The study compares weather datasets against ERA5 and measures how changing weather inputs affects offshore generation forecasts.

**Scope:** BE, DE, FR, DK1, DK2 and PT. Forecast delivery years **2024–2025**, daily 18:00 Europe/Brussels origins and 24-hour generation horizons. NL and ES are excluded. TimesFM3 and Timestral are the primary generation models. Chronos2 and T0 Gamma support the appendix; Ridge and XGBoost are archived supplementary baselines.

This is a **retrospective association study**. The weather archive does not identify original issue times, selected forecast runs or lead times. ERA5 is a reanalysis proxy. These results do not establish an operational day-ahead advantage or a causal weather-to-generation effect.

## Presented results

![Offshore generation rMAE](results/figures/all_models_rmae_figures/rmae_heatmap_by_generation_model.png)

- [Slide-to-data-and-code index](docs/slide_index.md)
- [Wind-speed accuracy](results/figures/all_models_rmae_figures/weather_speed_rmae_heatmap.png) and [wind-direction accuracy](results/figures/all_models_rmae_figures/weather_direction_rmae_heatmap.png)
- [TimesFM3 power error by wind speed](results/figures/weather_power_improvement_figures/timesfm3_pooled_speed_bubbles_by_model.png)
- [ICON-D2 weather/power comparison by speed](results/figures/icon_d2_evaluation_audit/icon_d2_weather_vs_power_mae_by_speed.png)
- [ICON-D2 direction comparison in polar coordinates](results/figures/wind_direction_power_figures/icon_d2_weather_vs_power_mae_by_direction_polar.png)
- [Exact embedded exhibits from the deck](results/presented/) and [tables behind the analysis](results/tables/)

`rMAE = candidate generation MAE / matched GFS generation MAE`.

`MAE change (%) = 100 × (candidate MAE / matched GFS MAE − 1)`.

Values below 1 or negative changes indicate lower error. Each candidate uses its own spatially and temporally matched GFS control. Pairwise coverage differs between candidates, so the heatmaps are not a common-sample ranking across all cells.

## Reproduce the results

Use Python 3.13. Model inference and model downloads are **not needed** to recreate the analysis from the published forecast archive.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
gh auth login
python scripts/fetch_data.py
python scripts/verify_data.py
python scripts/validate_forecasts.py
python -m pytest -q
python scripts/reproduce.py
```

The data command downloads three checksum-verified assets from release **v1.0.0** in this repository. For a private repository, the GitHub CLI account needs read access. Downloaded files remain outside Git. To use already downloaded archives: `python scripts/fetch_data.py --archive-dir /path/to/archives`.

To regenerate only the overview, speed or direction figures:

```bash
python scripts/reproduce.py --stage overview
python scripts/reproduce.py --stage speed
python scripts/reproduce.py --stage direction
```

Full reproduction additionally recomputes paired statistics and audit tables. It can take several minutes. Numerical tables are the comparison contract; PNG/PDF rasterization can vary slightly across font/platform versions.

## Data, code and result organization

| Location | Contents |
|---|---|
| `data/raw_weather/` | Six supplied offshore weather parquet files and spatial-coverage exclusions, downloaded from the release |
| `data/targets/` | Frozen hourly actual generation and TSO forecasts, including historical context |
| `outputs/weather_model_comparison_2024_2025/prepared/` | Height-normalized weather and target inputs |
| `outputs/weather_model_comparison_2024_2025/forecasts/` | Saved forecasts consolidated into one parquet per configuration |
| `scripts/` | Portable preparation, original inference adapters, evaluation, plots and audits |
| `config/` | Study settings, data checksums, model archive index and slide provenance |
| `results/figures/` | PNG/PDF figures and reproducible analysis outputs |
| `results/presented/` | Unchanged embedded figures extracted from the supplied deck |
| `results/tables/` | Metrics, support counts and audit tables |

See [methods](docs/methods.md), [data provenance](docs/data_provenance.md), [findings and qualifications](docs/findings.md), and [inference instructions](docs/inference.md).

The full client deck is deliberately not copied here: it contains unrelated sections. `config/presentation_source.json` records its SHA-256, relevant slide numbers and text; `results/presented/` retains only the relevant embedded figures. No model weights, secrets, environment files, private tokens or machine caches are included.
