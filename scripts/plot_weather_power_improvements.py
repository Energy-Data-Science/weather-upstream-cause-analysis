"""Compare saved weather and downstream skill improvements against GFS."""
from pathlib import Path
import os
import pandas as pd

BASE = Path(os.environ.get('WEATHER_STUDY_OUTPUT', Path(__file__).resolve().parents[1] / 'outputs/weather_model_comparison_2024_2025'))
os.environ.setdefault('MPLCONFIGDIR', str(BASE / 'matplotlib_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from report_offshore_weather_comparison import WEATHER_LABELS, FIGURE_ZONES

ORDER = ['ncep_gfs_global', 'icon_eu', 'icon_global', 'icon_d2',
         'meteofrance_arpege_europe', 'arome_france',
         'meteofrance_arome_france_hd', 'dmi_harmonie_arome_europe',
         'knmi_harmonie_arome_netherlands']
COLORS = ['#222222', '#0072B2', '#009E73', '#7851A9', '#E69F00',
          '#D55E00', '#CC79A7', '#56B4E9', '#8C564B']
MARKERS = ['*', 'o', 's', 'D', '^', 'v', 'P', 'X', '<']


def main():
    out = BASE / 'weather_power_improvement_figures'
    out.mkdir(exist_ok=True)
    weather = pd.read_csv(BASE / 'weather_matched_vs_gfs.csv', dtype={'year': str})
    power = pd.read_csv(BASE / 'downstream_matched_vs_gfs.csv', dtype={'year': str})
    weather = weather[weather.year.eq('2024-2025')].copy()
    power = power[power.year.eq('2024-2025') & power.family.isin(['timesfm3', 'timestral'])
                  & power.zone.isin(FIGURE_ZONES) & power.both_series_complete
                  & power.role.eq('forecast_candidate')].copy()
    weather = weather.rename(columns={'points': 'weather_points'})
    joined = power.merge(weather[['zone', 'weather_model', 'weather_points', 'n_hours',
                                 'rmse', 'gfs_rmse', 'mae', 'gfs_mae', 'rmse_change_pct']],
                         on=['zone', 'weather_model'], validate='many_to_one', suffixes=('_power', '_weather'))
    joined['weather_mae_change_pct'] = 100 * (joined.mae_weather / joined.gfs_mae_weather - 1)
    joined['power_mae_change_pct'] = joined.mae_change_pct
    joined.to_csv(out / 'weather_power_improvements.csv', index=False)
    plt.rcParams.update({'font.size': 11, 'pdf.fonttype': 42})
    for metric in ['mae']:
        xcol = 'weather_mae_change_pct'
        xmin, xmax = joined[xcol].min(), joined[xcol].max()
        ymin, ymax = joined.power_mae_change_pct.min(), joined.power_mae_change_pct.max()
        for family in ['timesfm3', 'timestral']:
            fig, axes = plt.subplots(2, 3, figsize=(13.5, 9), sharex=True, sharey=True)
            for ax, zone in zip(axes.flat, FIGURE_ZONES):
                subset = joined[joined.family.eq(family) & joined.zone.eq(zone)]
                ax.axhline(0, color='#777777', lw=.8)
                ax.axvline(0, color='#777777', lw=.8)
                ax.grid(alpha=.18)
                for model, color, marker in zip(ORDER, COLORS, MARKERS):
                    row = subset[subset.weather_model.eq(model)]
                    if row.empty:
                        continue
                    ax.scatter(row[xcol], row.power_mae_change_pct,
                               s=125 if model == ORDER[0] else 85,
                               c=color, marker=marker, edgecolors='white', linewidths=.65, zorder=3)
                ax.set_title(zone, fontweight='bold')
                ax.set_xlim(min(-2, xmin - 4), max(2, xmax + 4))
                ax.set_ylim(min(-1, ymin - 1), max(1, ymax + 1))
            fig.suptitle(f'{family}: weather MAE change versus power MAE change', fontsize=17, y=.98)
            fig.supxlabel('Weather wind-speed MAE change versus GFS (%)', y=.20)
            fig.supylabel('Power MAE change versus GFS (%)', x=.015)
            handles = [Line2D([], [], marker=m, color=c, linestyle='None', markersize=9,
                              label=WEATHER_LABELS[k]) for k, c, m in zip(ORDER, COLORS, MARKERS)]
            fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .075), ncol=5, frameon=False)
            fig.subplots_adjust(left=.085, right=.98, top=.91, bottom=.28, hspace=.23, wspace=.12)
            stem = out / f'weather_{metric}_vs_power_mae_{family}'
            fig.savefig(stem.with_suffix('.png'), dpi=180)
            fig.savefig(stem.with_suffix('.pdf'))
            plt.close(fig)
    (out / 'README.md').write_text('# Weather and generation skill improvements\n\n'
        'MAE change (%) = 100 × (candidate MAE / matched GFS MAE − 1). Negative values mean reductions. '
        'The horizontal axis measures wind-speed error against ERA5; the vertical axis measures generation MAE. '
        'The lower-left quadrant improves both. GFS is the origin. NL is excluded.\n\n'
        'Weather and generation scores come from their existing pairwise matched comparisons; '
        'their evaluation hours and spatial supports can differ. These plots show retrospective associations, '
        'not causal effects. No forecast inference was rerun. Model legend follows the requested reference order.\n')
    print(out)


if __name__ == '__main__':
    main()
