# Findings and qualifications

1. ICON-EU and ICON Global generally reduce wind-speed and direction MAE against ERA5 relative to GFS, although exceptions depend on zone and metric.
2. Weather dataset choice affects generation forecasts. The strongest dataset depends on the generation model, zone, metric and comparison support. ICON-D2 reduces TimesFM3 generation MAE by about 8.7% in BE, 3.0% in DE and 4.4% in each Danish zone relative to matched GFS. Timestral gains are about 11.9% in BE and 4–5% in Denmark, while DE is essentially tied. PT has no ICON-D2 coverage. DK1 and DK2 are bidding zones in the same country.
3. Better weather accuracy often accompanies lower generation MAE, but percentage reductions are not proportional. Some datasets improve generation even when standalone weather errors worsen. Each metric has its own error units and aggregation weights.
4. Selected overall-winning combinations often improve generation most at low/moderate reference wind speeds. ICON-D2's largest TimesFM3 percentage reductions occur at 2–4 m/s, while 5–8 m/s contains many samples and clear gains. Large bubbles show counts, not larger gains. High-speed bins are less populated.
5. ICON-D2 direction improvements are particularly strong for southerly winds, with generation improvements in both TimesFM3 and Timestral. The sector with the best weather improvement need not have the largest generation improvement.

## Scope corrections to the slide takeaways

The presentation uses shorthand such as 'better weather leads to better power forecasts' and 'divergence at very low/high speeds'. Read these as retrospective patterns, not established causal mechanisms or universal claims. The follow-up matched-sample audit finds larger extreme-speed gaps for some models, while ICON-EU/Global can have larger gaps at middle speeds. The direction/speed bubble figures condition on overall-winning model–zone combinations, so they cannot establish an all-case model ranking. Root cause requires controlled interventions.

The 'approximately 30% versus TSO' annotation on slide 110 refers to equal-zone-average MAE reduction and depends on generation family, weather dataset and sample matching. It is not the rMAE-versus-GFS heatmap's percentage and should not be read as a weather-only causal gain. The source deck and its annotations are preserved as presented; these qualifications accompany them rather than changing the supplied presentation.
