# All-model generation rMAE

rMAE = candidate generation MAE / matched GFS generation MAE. A value of 0.90 means a 10% MAE reduction; 1.00 means equal MAE. The dot plot uses 196 completed candidate–GFS comparisons, including GFS reference rows; the heatmap shows only the 98 TimesFM3 and Timestral comparisons. The CSV and dot plot include Chronos2, TimesFM3, T0 Gamma and Timestral and BE, DE, FR, DK1, DK2 and PT. NL and ES are excluded. ERA5 and restricted-point GFS controls are not separate weather candidates; the appropriate GFS control is the denominator.

Each candidate–GFS pair matches origin, timestamp, horizon and spatial point set. Different candidate pairs may have different evaluation dates and sample counts. rMAE compares each model's relative response to weather inputs, and does not rank absolute accuracy across generation models. No selection for winning candidates is applied. Missing combinations are blank in the dot plot and grey with a dash in the heatmap.

The dot plot offsets markers vertically solely to separate generation families on a categorical weather row. Both plots retain identical scales across panels. The heatmap is centred at 1, with blue indicating improvement and red indicating deterioration; the colour scale spans 0.87–1.05. All plotted values lie inside the scales. Numerical labels show three decimals and underlying CSV values retain full precision.

These are retrospective comparisons. Forecast issue-time and TSO vintage provenance remain unverified; archived model configurations were selected using 2024–2025 outcomes. No inference was rerun.
