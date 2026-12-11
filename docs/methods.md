# Evaluation methods

## Scope and sample keys

Use UTC forecast delivery years 2024 and 2025. Daily origins are 18:00 Europe/Brussels, converted to UTC with DST. Every saved origin predicts 24 hours, with keys `(cutoff_utc, timestamp, horizon)`. The preceding December 31 origin contributes early January 1 delivery hours. Fixed 24-hour horizons can have a one-hour overlap/gap at DST; forecasts from different origins remain distinct evaluation tasks.

Generation forecasts use actual history, weather covariates (speed and sine/cosine direction at each covered point), and TSO generation forecasts. Context is 2,208 hours for TimesFM3, Timestral and T0 Gamma, 2,160 for Chronos2, and the archived zone-specific policies for XGBoost. Historical context may interpolate actual gaps of at most 48 hours. Evaluation actuals are never interpolated. Covariates interpolate at most three consecutive missing hours separately within context and future windows. Longer gaps exclude that origin.

## Weather height and spatial coverage

Retain supplied 100 m values, including values apparently estimated upstream. Fill missing 100 m speeds using log-height interpolation of positive 80/120 m speeds. If only one height is present, use `U100 = Uh × (100/h)^0.11`. This exponent is a fallback assumption. Direction interpolation is circular. Missing coverage remains missing; each regional model uses only its supplied covered points. When a generation candidate covers fewer points, run/use a GFS control with that exact point subset. The supplied exclusions also remove FR ERA5 point 4. Data/audit tables record point sets and all exclusions.

## Metrics and matching

MAE is the mean absolute forecast-minus-actual error in MW. Candidate and GFS generation forecasts match exact origin, delivery timestamp, horizon and point set. TSO comparisons use the same actuals and the same forecast-hour rows. Weather verification against ERA5 pools point-hour absolute errors, without averaging directions or speeds spatially before computing error. Direction absolute error is `abs((forecast_deg − reference_deg + 180) mod 360 − 180)`, in [0,180] degrees. Wind-speed units are provisionally m/s because the API request metadata is absent.

`rMAE = candidate MAE / matched GFS MAE` and `change = 100 × (rMAE − 1)`. Changes are ratios of aggregate MAEs, not means of hourly percentage errors. Spatial/temporal support varies between pairs. Do not rank absolute generation-family accuracy from their relative-to-GFS ratios alone.

## Speed bubbles

Select model–zone combinations with lower pooled 2024–2025 generation MAE than their GFS control, separately for TimesFM3 and Timestral. Include all their valid forecast-hour outcomes, including locally worse speed bins. Define 1 m/s bins using ERA5 spatial mean speed at available reference points. Pool generation errors in MW across selected zones, then compute the ratio of MAEs. This gives higher-generation zones more influence. Bubble area is proportional to sample count, not effect size. Plot bins with at least 100 matched forecast-hour samples and 10 forecast origins. Points above the +10% plotting cap have labelled boundary triangles. The full negative range is retained.

The ICON-D2 weather/power overlay additionally requires complete candidate/GFS/ERA5 speeds at all relevant points; this removes four power-evaluation rows per generation family compared with the separate speed bubbles. Within that overlay both outcomes use identical rows, but weather errors weight points equally and power errors are in MW.

## Direction bubbles and polar figures

Define 30-degree sectors by circular mean ERA5 reference direction; north wraps across 345–15 degrees. Exclude undefined sine/cosine vectors and spatial resultant length below 0.1. Retain low-speed hours, while recognizing direction is less physically informative near calm. Compute weather error pointwise before averaging. Apply the same winner selection and sample threshold as speed figures. Polar angles have north up and increase clockwise. Signed radial labels use an offset radius `upper bound − change`: negative MAE changes are outside the dashed zero ring and larger reductions are farther outward. Bubble area still encodes counts.

## Statistical and interpretative limits

Seven-calendar-day block bootstrap intervals account for some serial correlation, with paired model draws. They are pointwise intervals and do not correct for historical model/configuration selection or multiple comparisons. Selection used 2024–2025 outcomes; this is not a fresh holdout. Sparse extreme-wind bins have more uncertainty. Point-count and country-mix differences can change pooled relationships.

Changing a weather dataset changes historical and future speed/direction inputs together. The experiment does not isolate a causal speed effect. Controlled future-speed/direction replacements, held-out calibration and original issue-time/vintage verification remain future work.
