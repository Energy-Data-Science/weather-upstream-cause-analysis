"""Point-hour weather speed and circular-direction MAE relative to matched GFS."""
from plot_weather_power_improvements import BASE, ORDER, WEATHER_LABELS, FIGURE_ZONES
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

DEST = BASE / 'all_models_rmae_figures'


def save(fig, stem):
    for ext in ['png', 'pdf']:
        fig.savefig(DEST / f'{stem}.{ext}', dpi=190, bbox_inches='tight')
    plt.close(fig)


def main():
    DEST.mkdir(exist_ok=True)
    manifest = json.loads((BASE / 'manifest.json').read_text())
    rows = []
    for zone in FIGURE_ZONES:
        era = pd.read_parquet(BASE / 'prepared' / f'{zone}__era5.parquet')
        gfs = pd.read_parquet(BASE / 'prepared' / f'{zone}__ncep_gfs_global.parquet')
        for item in manifest:
            model = item['weather_model']
            if item['zone'] != zone or item['role'] != 'forecast_candidate' or model not in ORDER:
                continue
            candidate = pd.read_parquet(BASE / 'prepared' / f'{zone}__{model}.parquet')
            points = [p for p in item['points'] if all(f'{f}_p{p}' in d for d in [candidate, era, gfs] for f in ['speed', 'sin', 'cos'])]
            if not points:
                continue
            cols = [f'{f}_p{p}' for p in points for f in ['speed', 'sin', 'cos']]
            # One complete common time/point mask for both speed and direction.
            good = era.index.year.isin([2024, 2025])
            for d in [era, candidate, gfs]:
                good &= np.isfinite(d[cols]).all(axis=1)
                for p in points:
                    good &= np.hypot(d[f'sin_p{p}'], d[f'cos_p{p}']).gt(1e-8)
            def values(d, feature):
                return d.loc[good, [f'{feature}_p{p}' for p in points]].to_numpy(dtype=float)
            reference_speed = values(era, 'speed')
            reference_angle = np.arctan2(values(era, 'sin'), values(era, 'cos'))
            for metric in ['speed', 'direction']:
                errors = []
                for d in [candidate, gfs]:
                    if metric == 'speed':
                        err = np.abs(values(d, 'speed') - reference_speed)
                    else:
                        delta = np.arctan2(values(d, 'sin'), values(d, 'cos')) - reference_angle
                        err = np.rad2deg(np.abs(np.arctan2(np.sin(delta), np.cos(delta))))
                        assert np.all(err <= 180 + 1e-8)
                    errors.append(float(err.mean()))
                rows.append(dict(zone=zone, weather_model=model, metric=metric,
                                 points=','.join(map(str, points)), n_hours=int(good.sum()),
                                 n_point_hours=int(good.sum()) * len(points),
                                 first=str(era.index[good].min()), last=str(era.index[good].max()),
                                 mae=errors[0], gfs_mae=errors[1], rmae=errors[0]/errors[1]))
    data = pd.DataFrame(rows)
    data.to_csv(DEST / 'weather_speed_direction_rmae.csv', index=False)
    plt.rcParams.update({'font.size': 11, 'pdf.fonttype': 42})
    low = np.floor(min(.99, data.rmae.min()) * 10) / 10
    high = np.ceil(max(1.01, data.rmae.max()) * 10) / 10
    norm = TwoSlopeNorm(vmin=low, vcenter=1, vmax=high)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#e5e5e5')
    for metric, name in [('speed', 'Wind speed'), ('direction', 'Wind direction')]:
        subset = data[data.metric.eq(metric)]
        matrix = subset.pivot(index='weather_model', columns='zone', values='rmae').reindex(index=ORDER, columns=FIGURE_ZONES)
        title = f'{name} forecast rMAE across weather models'
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(matrix.to_numpy(), cmap=cmap, norm=norm, aspect='auto')
        for (i, j), value in np.ndenumerate(matrix.to_numpy()):
            if np.isfinite(value):
                rgb = cmap(norm(value))[:3]
                lum = .2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
                ax.text(j, i, f'{value:.3f}', ha='center', va='center', color='white' if lum < .5 else '#222222')
            else:
                ax.text(j, i, '—', ha='center', va='center', color='#777777')
        ax.set_xticks(range(len(FIGURE_ZONES)), FIGURE_ZONES)
        ax.set_yticks(range(len(ORDER)), [WEATHER_LABELS[k] for k in ORDER])
        fig.suptitle(title, fontsize=17, y=.98)
        fig.text(.55, .925, 'rMAE = model MAE / matched GFS MAE; < 1 is better', ha='center', fontsize=11, color='#444444')
        fig.subplots_adjust(left=.24, right=.88, top=.86, bottom=.08)
        cax = fig.add_axes([.91, .18, .02, .59])
        fig.colorbar(im, cax=cax, label='rMAE')
        save(fig, f'weather_{metric}_rmae_heatmap')

        fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharex=True, sharey=True)
        for ax, zone in zip(axes.flat, FIGURE_ZONES):
            ax.axvline(1, color='#555555', linestyle='--', lw=1)
            ax.scatter(matrix[zone], np.arange(len(ORDER)), color='#0072B2', s=55, zorder=3)
            ax.set_xlim(low, high)
            ax.set_ylim(len(ORDER)-.4, -.6)
            ax.set_yticks(range(len(ORDER)), [WEATHER_LABELS[k] for k in ORDER])
            ax.grid(axis='x', alpha=.2)
            ax.set_title(zone, fontsize=14, fontweight='bold')
        fig.suptitle(title, fontsize=17, y=.98)
        fig.text(.55, .925, 'rMAE = model MAE / matched GFS MAE; < 1 is better', ha='center', fontsize=11, color='#444444')
        fig.supxlabel('rMAE', y=.03)
        fig.subplots_adjust(left=.15, right=.985, top=.86, bottom=.09, hspace=.18, wspace=.12)
        save(fig, f'weather_{metric}_rmae_faceted_dot_plot')
    (DEST / 'weather_rmae_methods.md').write_text('''# Weather rMAE methods

Wind speed and wind direction are verified against ERA5 for 2024–2025. rMAE = candidate MAE / GFS MAE on identical point-hours for each candidate–GFS pair. All available candidate coverage is used, restricted to ERA5/GFS shared points; there is no selection for winning candidates. The same complete speed/direction point-hour mask is used for both metrics. Pointwise absolute errors are pooled, without spatial averaging before error calculation. Direction MAE uses the shortest circular angular difference, from 0 to 180 degrees. Direction errors include low-speed hours; direction becomes less physically informative near calm conditions. Near-zero sine/cosine vector norms are excluded.

These weather matrices have one value per zone/weather dataset, so no generation-model facets are needed. Both weather metrics use the same colour and dot-axis limits, derived from their combined range. Grey cells/dashes and absent dots indicate unavailable combinations. NL and ES are excluded.

Evaluation samples are pairwise matched weather point-hours, not the generation forecasts' restricted origin/hour sample. Candidate coverage and date ranges vary between pairs; the CSV records exact points and counts. The GFS denominator is recalculated on each candidate's shared points and hours. ERA5 is a reanalysis proxy. Forecast issue-time/lead-time provenance is unverified, so these results do not certify operational lead-time skill. Units for speed are provisional; rMAE is unitless. No inference was rerun.
''')
    print(data.groupby('metric').rmae.agg(['min', 'max', 'count']).to_string())


if __name__ == '__main__':
    main()
