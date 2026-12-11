# Optional model inference

The supported, verified reproduction path starts from saved forecasts and regenerates tables and figures without downloading model weights. Full neural inference is materially more expensive and depends on upstream packages and checkpoint access.

`requirements-inference.txt` records versions from the original inference environment. `scripts/foundation_runtime.py` preserves the exact T0 Gamma and Timestral adapter. T0 Gamma revision: `e08aee083778f1f32da4974c0a34276776a35c52`; Timestral checkpoint revision: `9874d252ab0aae16f7f7c999f98f98d6ad7d8365`. Timestral package source is pinned to Git commit `a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff`. TimesFM3 used `timesfm==3.0.2`, checkpoint `google/timesfm-3.0-pytorch`, 2,208-hour contexts, `make_positive=True`, `use_znorm=True`. Chronos2 used `amazon/chronos-2`, median output, independent batch items and 2,160-hour contexts. Original TimesFM3/Chronos2 checkpoint commit IDs were not recorded; the saved forecasts are the exact numerical record, and inference from a later checkpoint revision is not guaranteed identical.

Ridge is supplementary: standardized features, alpha=10, 65% Ridge and 35% TSO blend. Archived zone-specific XGBoost parameters and lag recursion are preserved in `compare_offshore_weather_models.py`. The source settings were frozen from earlier experiments, some selected on the same evaluation years.

Prepare from bundled raw weather and frozen targets:

```bash
export WEATHER_STUDY_OUTPUT="$PWD/.build/rerun"
python scripts/compare_offshore_weather_models.py prepare
```

This output directory is separate from the published consolidated archive, which is read-only to the inference runner. Prepare with the bundled data first. Install inference dependencies in a separate environment, then download the official model checkpoints into its Hugging Face cache (and `data/model_cache` for the T0/Timestral wrapper) according to provider access/terms. Offline loading defaults to `HF_HUB_OFFLINE=1`; use `HF_HUB_OFFLINE=0` when intentionally downloading. No tokens should be saved in the repository.

```bash
pip install -r requirements-inference.txt
HF_HUB_OFFLINE=0 python scripts/compare_offshore_weather_models.py run --family timesfm3 --zones BE --weather-models icon_eu --device cpu --batch-size 1 --max-cutoffs 2
```

A limited pilot is not a complete evaluation. For a full rerun, use the same fresh output directory and omit `--max-cutoffs`; repeat per family and weather dataset. GPU kernels, compile settings, package/model revisions and hardware may alter numerical results. The historical Timestral run used an MPS-compatible CPU float64 scaling step and compiled neural inference; the wrapper preserves this behavior when MPS/compile is selected. Publication validation regenerates analysis from frozen predictions and does not claim that all checkpoint inference was rerun on another machine.
