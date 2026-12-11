# Source slides and reproduction map

Source: Coreso update for November 9, supplied as a PPTX on December 11, 2026. Full-file SHA-256 and exact extracted text appear in `config/presentation_source.json`; embedded exhibit hashes are in `config/presented_figures.json`. Slides 110–113 are the main weather section; 123–128 are its appendix. Other client-deck sections are not distributed here.

| Slide | Exhibit / topic | Reproduction code | Numerical source |
|---|---|---|---|
| 110 | TimesFM3 / Timestral generation rMAE versus matched GFS | `scripts/plot_all_models_rmae.py` | `downstream_matched_vs_gfs.csv`, pooled 2024–2025 rows |
| 111 | TimesFM3 speed MAE change versus generation MAE change | `scripts/plot_weather_power_improvements.py` | `weather_matched_vs_gfs.csv` joined to `downstream_matched_vs_gfs.csv` |
| 112 | TimesFM3 generation MAE by speed, bubbles encode samples | `scripts/plot_timesfm3_winners_by_speed.py` | Archived candidate/GFS forecasts + prepared ERA5 |
| 113 | Conclusion wording | `docs/findings.md` | Evidence above, with qualifications |
| 123 | Direct speed and circular-direction weather rMAE | `scripts/plot_weather_rmae.py` | Prepared candidate/GFS/ERA5, pairwise point-hour matches |
| 124 | Four-family generation rMAE appendix | `scripts/plot_all_models_rmae.py` (also generates `rmae_heatmap_four_families.png`) | Same paired generation metrics; exact four-panel figure retained in `results/presented/slide_124_image_1.png` |
| 125 | ICON-D2 speed and generation MAE by speed | `scripts/check_icon_d2_weather_power_speed.py` | Exact shared weather/power samples from archived forecasts and prepared weather |
| 126 | ICON-D2 direction and generation MAE, polar view | `scripts/plot_direction_power_comparisons.py`, then `scripts/plot_direction_polar.py` | Direction-sector MAEs on matched samples |
| 127 | TimesFM3 direction MAE versus generation MAE | `scripts/plot_direction_power_comparisons.py` | Weather direction metrics and paired generation MAE |
| 128 | TimesFM3 generation MAE by direction, polar view | `scripts/plot_direction_power_comparisons.py`, then `scripts/plot_direction_polar.py` | 30-degree ERA5 sectors, pooled selected configurations |

Some slides contain multiple copies of the same embedded exhibit or cropped/annotated versions. Every embedded image is retained separately with its original SHA-256. Slide text/annotations are in the provenance JSON; figure images themselves do not include PowerPoint text-box overlays. The full presentation is not recreated or changed.

Current main heatmaps show only TimesFM3 and Timestral as requested. The earlier four-family appendix exhibit remains unchanged in the presented archive. Figures additionally include the Timestral versions of speed/direction analyses, Cartesian and polar plots, and direct weather comparisons, even where the deck shows only TimesFM3.
