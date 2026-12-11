# Offshore weather-model comparison, 2024–2025

Status: 360/360 model/zone/weather configurations complete. Generated 2026-12-11T11:30:24.504036+01:00.

This is a retrospective covariate comparison. Forecast issue times, selected API endpoint, native wind-speed units, and as-of availability are not supplied. No operational day-ahead skill or causal effect is established.

## Inputs and safeguards

- BE, DE, FR, DK1, DK2, PT offshore only. NL and ES are excluded from this publication.
- Daily 18:00 Brussels origins; 24-hour horizon. Scores use UTC delivery years 2024–2025. The preceding Dec 31 origin supplies early Jan 1 hours. DST can produce a one-hour overlap/gap; origins remain distinct evaluation keys.
- Keep each weather model inside its supplied spatial coverage. Compare against GFS on the same point subset and exact origin/delivery keys. Compare weather against ERA5 only where both cover a point.
- Exclude ENTSO-E Actual Consumption from generation. Prefer Actual Aggregated over overlapping legacy labels. Fill missing observations from the existing legacy generation files where available; never interpolate test actuals.
- Historical target gaps up to 48 hours are interpolated inside the context only. Covariate gaps up to 3 hours are interpolated within context/future separately; longer missing blocks exclude the window. This is a documented stricter covariate policy than the archived experiments.
- NL ERA5 point 4 has conflicting duplicate series and is excluded. The supplied CSV also excludes FR ERA5 point 4, even though parquet values exist; the exclusion is honored.
- Preserve supplied 100 m values, including already estimated columns. Use log-height interpolation between positive 80/120 m speeds when 100 m is absent. With one height, use U100=Uh*(100/h)^0.11. Direction uses circular interpolation or the available height. No second conversion is applied to supplied 100 m.
- Constant supplied 100 m/80 m or 100 m/120 m ratios are flagged in supplied_100m_conversion_audit.csv; their original estimation method is not documented. Speed units remain provisional until the API request is identified.

## Frozen model settings

| Family | Context hours | Settings/source |
|---|---:|---|
| Chronos2 | 2160 | Archived best offshore weather + TSO case, median, independent batch items; amazon/chronos-2 |
| TimesFM3 | 2208 | Saved offline notebook, weather + TSO, make_positive and use_znorm |
| T0 gamma | 2208 | Pinned archived revision; median, trim, symmetric averaging, nonnegative and integer snapping |
| Timestral | 2208 | Pinned archived revision; median; float64 statistics on CPU, compiled neural inference on MPS |
| XGBoost BE/DE/FR | 720 training + 168 lag warmup | Archived 80 trees, depth 2, eta .06, subsample/column .8, lambda 10; recursive lags |
| XGBoost NL/DK1/DK2 | 720 input hours | Archived 120 trees, depth 4, eta .05, subsample/column .9, lambda 1; fixed past lags, matching original notebook |
| Ridge | 2208 | Supplementary dashboard baseline: standardize, alpha 10, calendar + weather + TSO, 65% Ridge + 35% TSO. No archived offshore Ridge optimum exists |

Archived best variants were selected on 2024–2025 outcomes; these are frozen retrospective choices, not an untouched model-selection holdout. Historical family scores have different targets/coverage/origins and must not be ranked against the new matched results.

## Reading the outputs

- run_completion.csv: completion for every expected configuration. Missing/partial cells are not completed annual results.
- downstream_matched_vs_gfs.csv: annual and pooled MAE/RMSE/R², matched TSO/persistence, paired daily-loss change and 7-day block-bootstrap interval. Negative MAE change favors the candidate. Each pair can cover different dates, so do not turn pairwise rows into an unmatched global leaderboard.
- weather_matched_vs_gfs.csv: speed differences against ERA5 on identical hours/points for each candidate and GFS. ERA5 is a reanalysis proxy, and differing model grid cells add representativeness error.
- weather_power_error_associations.csv: signed and absolute error associations; these do not identify upstream causation.

## Weather comparison against ERA5

Candidate and GFS are evaluated on identical weather hours/points within each row. Units are as supplied. These weather scores do not measure operational lead-time forecast skill.

| Zone | Lowest matched speed RMSE candidate | RMSE | GFS RMSE on same rows | Change |
|---|---|---:|---:|---:|
| BE | icon_d2 | 1.232 | 1.359 | -9.4% |
| DE | icon_d2 | 1.214 | 1.329 | -8.6% |
| FR | icon_eu | 1.254 | 1.569 | -20.1% |
| DK1 | icon_d2 | 1.283 | 1.587 | -19.1% |
| DK2 | icon_global | 1.276 | 1.418 | -10.0% |
| PT | icon_eu | 1.771 | 2.907 | -39.1% |

The displayed candidates can have different temporal/spatial coverage. Consult n_hours and points before comparing rows.

Sources: [Open-Meteo historical forecast API](https://open-meteo.com/en/docs/historical-forecast-api) describes stitched initial forecast hours and recommends individual runs for lead-time evaluation. [NREL offshore wind assessment](https://www.nrel.gov/docs/fy14osti/60573.pdf) discusses offshore shear and its dependence on stability; alpha .11 here is a fallback assumption, not an observed site profile.
