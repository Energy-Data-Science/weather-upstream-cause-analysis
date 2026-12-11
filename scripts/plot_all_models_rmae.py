"""Faceted dot and heatmap comparisons relative to pairwise matched GFS."""
from plot_weather_power_improvements import BASE, ORDER, WEATHER_LABELS, FIGURE_ZONES
FAMILIES = ['chronos2', 'timesfm3', 't0_gamma', 'timestral']
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm

DEST = BASE / 'all_models_rmae_figures'
LABELS = {'ridge': 'Ridge', 'xgboost': 'XGBoost', 'chronos2': 'Chronos2',
          'timesfm3': 'TimesFM3', 't0_gamma': 'T0 Gamma', 'timestral': 'Timestral'}
COLORS = ['#009E73', '#CC79A7', '#7851A9', '#D55E00']
MARKERS = ['s', 'D', 'P', 'X']


def save(fig, stem):
    for ext in ['png', 'pdf']:
        fig.savefig(DEST / f'{stem}.{ext}', dpi=190, bbox_inches='tight')
    plt.close(fig)


def main():
    DEST.mkdir(exist_ok=True)
    raw = pd.read_csv(BASE / 'downstream_matched_vs_gfs.csv', dtype={'year': str})
    data = raw[raw.year.eq('2024-2025') & raw.role.eq('forecast_candidate')
               & raw.both_series_complete & raw.zone.isin(FIGURE_ZONES)
               & raw.family.isin(FAMILIES) & raw.weather_model.isin(ORDER)].copy()
    assert not data.duplicated(['zone', 'family', 'weather_model']).any()
    assert data.gfs_mae.gt(0).all()
    data['rmae'] = data.mae / data.gfs_mae
    assert np.allclose(100 * (data.rmae - 1), data.mae_change_pct)
    data.to_csv(DEST / 'rmae_matched_gfs.csv', index=False)
    plt.rcParams.update({'font.size': 11, 'pdf.fonttype': 42})

    fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharex=True, sharey=True)
    offsets = np.linspace(-.29, .29, len(FAMILIES))
    for ax, zone in zip(axes.flat, FIGURE_ZONES):
        ax.axvspan(.87, 1, color='#0072B2', alpha=.035)
        ax.axvline(1, color='#555555', linewidth=1.2, linestyle='--')
        for family, offset, color, marker in zip(FAMILIES, offsets, COLORS, MARKERS):
            d = data[data.zone.eq(zone) & data.family.eq(family)].set_index('weather_model').reindex(ORDER)
            ax.scatter(d.rmae, np.arange(len(ORDER)) + offset, color=color,
                       marker=marker, s=44, edgecolors='white', linewidths=.4, zorder=3)
        ax.set_yticks(np.arange(len(ORDER)), [WEATHER_LABELS[k] for k in ORDER])
        ax.set_ylim(len(ORDER) - .4, -.6)
        ax.set_xlim(.87, 1.05)
        ax.set_xticks([.88, .92, .96, 1, 1.04])
        ax.grid(axis='x', alpha=.2)
        ax.set_title(zone, fontsize=14, fontweight='bold')
    handles = [Line2D([], [], color=c, marker=m, linestyle='None', markersize=7,
                      label=LABELS[f]) for f, c, m in zip(FAMILIES, COLORS, MARKERS)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.56, .015), ncol=4, frameon=False)
    fig.suptitle('Offshore wind generation forecast rMAE across weather models', fontsize=17, y=.98)
    fig.supxlabel('Generation rMAE', y=.085)
    fig.text(.55, .925, 'rMAE = model MAE / matched GFS MAE; < 1 is better',
             ha='center', va='top', fontsize=11, color='#444444')
    fig.subplots_adjust(left=.15, right=.985, top=.86, bottom=.15, hspace=.18, wspace=.12)
    save(fig, 'rmae_faceted_dot_plot')

    for heatmap_families in [['timesfm3','timestral'], FAMILIES]:
        fig, axes = plt.subplots(1 if len(heatmap_families)==2 else 2, 2, figsize=(15, 6.6 if len(heatmap_families)==2 else 11), sharex=True, sharey=True)
        norm = TwoSlopeNorm(vmin=.87, vcenter=1, vmax=1.05)
        cmap = plt.get_cmap('RdBu_r').copy()
        cmap.set_bad('#e5e5e5')
        for ax, family in zip(axes.flat, heatmap_families):
            matrix = data[data.family.eq(family)].pivot(index='weather_model', columns='zone', values='rmae').reindex(index=ORDER, columns=FIGURE_ZONES)
            im = ax.imshow(matrix.to_numpy(), cmap=cmap, norm=norm, aspect='auto')
            for (i, j), value in np.ndenumerate(matrix.to_numpy()):
                if np.isfinite(value):
                    rgb = cmap(norm(value))[:3]
                    luminance = .2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
                    ax.text(j, i, f'{value:.3f}', ha='center', va='center', fontsize=10,
                            color='white' if luminance < .5 else '#222222')
                else:
                    ax.text(j, i, '—', ha='center', va='center', color='#777777')
            ax.set_xticks(range(len(FIGURE_ZONES)), FIGURE_ZONES)
            ax.set_yticks(range(len(ORDER)), [WEATHER_LABELS[k] for k in ORDER])
            ax.tick_params(labelbottom=True)
            ax.set_title(LABELS[family], fontsize=14, fontweight='bold')
        fig.suptitle('Offshore wind generation forecast rMAE across weather models', fontsize=18, y=.98)
        fig.text(.55, .925, 'rMAE = model MAE / matched GFS MAE; < 1 is better',
                 ha='center', va='top', fontsize=11, color='#444444')
        fig.subplots_adjust(left=.16, right=.90, top=.79 if len(heatmap_families)==2 else .86, bottom=.10, hspace=.22, wspace=.12)
        cax = fig.add_axes([.935, .16, .014, .57])
        fig.colorbar(im, cax=cax, label='rMAE', ticks=[.88,.92,.96,1,1.04])
        save(fig, 'rmae_heatmap_by_generation_model' if len(heatmap_families)==2 else 'rmae_heatmap_four_families')
    (DEST / 'README.md').write_text('''# All-model generation rMAE

rMAE = candidate generation MAE / matched GFS generation MAE. A value of 0.90 means a 10% MAE reduction; 1.00 means equal MAE. The dot plot uses 196 completed candidate–GFS comparisons, including GFS reference rows; the heatmap shows only the 98 TimesFM3 and Timestral comparisons. The CSV and dot plot include Chronos2, TimesFM3, T0 Gamma and Timestral and BE, DE, FR, DK1, DK2 and PT. NL and ES are excluded. ERA5 and restricted-point GFS controls are not separate weather candidates; the appropriate GFS control is the denominator.

Each candidate–GFS pair matches origin, timestamp, horizon and spatial point set. Different candidate pairs may have different evaluation dates and sample counts. rMAE compares each model's relative response to weather inputs, and does not rank absolute accuracy across generation models. No selection for winning candidates is applied. Missing combinations are blank in the dot plot and grey with a dash in the heatmap.

The dot plot offsets markers vertically solely to separate generation families on a categorical weather row. Both plots retain identical scales across panels. The heatmap is centred at 1, with blue indicating improvement and red indicating deterioration; the colour scale spans 0.87–1.05. All plotted values lie inside the scales. Numerical labels show three decimals and underlying CSV values retain full precision.

These are retrospective comparisons. Forecast issue-time and TSO vintage provenance remain unverified; archived model configurations were selected using 2024–2025 outcomes. No inference was rerun.
''')
    print(f'{len(data)} comparisons; rMAE range {data.rmae.min():.4f}–{data.rmae.max():.4f}; {DEST}')


if __name__ == '__main__':
    main()
