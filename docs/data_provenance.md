# Data provenance and archive contents

The release includes the six source offshore weather parquet archives and every supplied spatial-exclusion CSV for BE, DE, FR, DK1, DK2 and PT. They retain source weather-model labels, point coordinates, dates, native heights and missing values. NL and onshore data are outside this publication. PT was added to the experiment on November 2, 2026.

The user described the source as API data but did not supply the exact endpoint, run selection, issue times, forecast lead times or wind-speed unit request. The archive is therefore not a certified forecast-vintage history. ERA5 serves as a reanalysis reference, not independent in-situ truth.

Frozen hourly target parquet files contain actual offshore generation, TSO offshore generation forecasts and calendar fields for the history/evaluation grid. The original source pipeline read ENTSO-E generation series, excluded `Actual Consumption`, preferred `Actual Aggregated` on overlaps, resampled hourly, and filled gaps from archived legacy generation observations. Exact source audits and missing-target counts are committed under results/tables/. Raw ENTSO-E collector payloads are not required to reproduce this frozen analytical input.

Prepared files retain the height-normalized pointwise weather series, restricted-point GFS controls and targets used by the original model runs. Archived forecasts are consolidated losslessly by configuration. Each parquet retains all original rows, keys, predictions, actuals, TSO values, persistence and point labels. No neural forecast inference is repeated during packaging. The archive index records origin and row counts; `scripts/validate_forecasts.py` checks them and independently reproduces matched MAEs.

Three release assets keep large binary data out of Git:

- `weather-inputs-v1.tar.gz`: source offshore weather, exclusions and frozen targets.
- `weather-prepared-v1.tar.gz`: prepared analytical inputs and original per-configuration completion/issue metadata.
- `weather-forecasts-v1.tar.gz`: consolidated model predictions for all six archived families, including reanalysis and restricted-point controls.

`config/data_release.json` records asset sizes and SHA-256 hashes. `config/data_files.csv` records each extracted file's size/hash. The original model/data-provider terms remain applicable. Repository access does not introduce a new redistribution licence for third-party data or model weights. No checkpoint weights or credentials are distributed.

The numerical snapshot was created for the November 2026 presentation and packaged on December 11, 2026. Data downloads are pinned to release v1.0.0, not refreshed automatically. Exact source-deck figure hashes are separate from newly generated charts, so later plot styling does not erase the presented evidence.
