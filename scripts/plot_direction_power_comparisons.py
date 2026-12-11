"""Direction equivalents of the five speed figures; no inference is rerun."""
from plot_weather_power_improvements import BASE, ORDER, COLORS, MARKERS, WEATHER_LABELS, FIGURE_ZONES
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DEST = BASE / 'wind_direction_power_figures'
KEYS = ['cutoff_utc', 'timestamp', 'horizon']
TICKS = np.arange(0, 361, 45)
COMPASS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW', 'N']


def angular_error(a, b):
    return np.abs((a-b+180) % 360-180)


def save(fig, name):
    for ext in ['png', 'pdf']:
        fig.savefig(DEST / f'{name}.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def overall_plots(scores):
    weather = pd.read_csv(BASE / 'all_models_rmae_figures/weather_speed_direction_rmae.csv')
    weather = weather[weather.metric.eq('direction')].copy()
    weather['direction_mae_change_pct'] = 100*(weather.rmae-1)
    data = scores.merge(weather[['zone', 'weather_model', 'direction_mae_change_pct', 'n_hours', 'n_point_hours', 'points']],
                        on=['zone', 'weather_model'], validate='many_to_one', suffixes=('', '_weather'))
    data.to_csv(DEST / 'direction_vs_power_mae_changes.csv', index=False)
    for family in ['timesfm3', 'timestral']:
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 9), sharex=True, sharey=True)
        for ax, zone in zip(axes.flat, FIGURE_ZONES):
            subset = data[data.family.eq(family) & data.zone.eq(zone)]
            ax.axhline(0, color='#777777', lw=.8)
            ax.axvline(0, color='#777777', lw=.8)
            ax.grid(alpha=.18)
            for model, color, marker in zip(ORDER, COLORS, MARKERS):
                d = subset[subset.weather_model.eq(model)]
                ax.scatter(d.direction_mae_change_pct, d.mae_change_pct, c=color, marker=marker,
                           s=125 if model==ORDER[0] else 85, edgecolors='white', linewidths=.65)
            ax.set_title(zone, fontweight='bold')
            ax.set_xlim(data.direction_mae_change_pct.min()-4, data.direction_mae_change_pct.max()+4)
            ax.set_ylim(data.mae_change_pct.min()-1, data.mae_change_pct.max()+1)
        fig.suptitle(f'{family}: wind-direction MAE change versus power MAE change', fontsize=17, y=.98)
        fig.supxlabel('Wind-direction MAE change versus GFS (%)', y=.18)
        fig.supylabel('Offshore generation MAE change versus GFS (%)', x=.015)
        handles = [Line2D([], [], color=c, marker=m, linestyle='None', markersize=8, label=WEATHER_LABELS[k])
                   for k, c, m in zip(ORDER, COLORS, MARKERS)]
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .04), ncol=5, frameon=False)
        fig.subplots_adjust(left=.085, right=.98, top=.91, bottom=.26, hspace=.23, wspace=.12)
        save(fig, f'weather_direction_mae_vs_power_mae_{family}')


def direction_bins(scores):
    weather_cache = {}
    forecast_cache = {}
    def weather(zone, model):
        key = (zone, model)
        if key not in weather_cache:
            weather_cache[key] = pd.read_parquet(BASE/'prepared'/f'{zone}__{model}.parquet')
        return weather_cache[key]
    def forecast(zone, family, model):
        key = (zone, family, model)
        if key not in forecast_cache:
            paths = sorted((BASE/'forecasts'/f'{family}__{zone}__{model}').glob('*.parquet'))
            d = pq.read_table([str(p) for p in paths], columns=KEYS+['actual_mw', 'forecast_mw']).to_pandas()
            assert not d.duplicated(KEYS).any()
            d = d[d.timestamp.dt.year.isin([2024,2025])]
            # Only GFS controls are reused across candidates.
            if model.startswith('ncep_gfs_global'):
                forecast_cache[key] = d
            return d
        return forecast_cache[key]
    pooled_rows = []
    audit = []
    selected = scores[scores.mae_change_pct.lt(0) & ~scores.weather_model.eq('ncep_gfs_global')]
    selected.to_csv(DEST/'selected_overall_winning_configurations.csv', index=False)
    for family in ['timesfm3', 'timestral']:
        frames = []
        for case in selected[selected.family.eq(family)].itertuples():
            era, candidate, gfs = [weather(case.zone, m) for m in ['era5', case.weather_model, case.gfs_control]]
            points = [p for p in str(case.points).split(',') if all(f'{f}_p{p}' in d for d in [era,candidate,gfs] for f in ['sin','cos'])]
            sincols = [f'sin_p{p}' for p in points]
            coscols = [f'cos_p{p}' for p in points]
            if not points:
                continue
            arrays = []
            valid = era.index.year.isin([2024,2025])
            for d in [era,candidate,gfs]:
                si, co = d[sincols].to_numpy(float), d[coscols].to_numpy(float)
                valid &= np.isfinite(si).all(axis=1) & np.isfinite(co).all(axis=1) & (np.hypot(si,co)>1e-8).all(axis=1)
                arrays.append(np.rad2deg(np.arctan2(si,co)) % 360)
            # Circular mean over reference points, with a resultant-length ambiguity filter.
            rs = np.sin(np.deg2rad(arrays[0])).mean(axis=1)
            rc = np.cos(np.deg2rad(arrays[0])).mean(axis=1)
            resultant = np.hypot(rs,rc)
            valid &= resultant >= .1
            ref = np.rad2deg(np.arctan2(rs,rc)) % 360
            w = pd.DataFrame({'reference_direction':ref,
                              'direction_candidate_ae':angular_error(arrays[1],arrays[0]).mean(axis=1),
                              'direction_gfs_ae':angular_error(arrays[2],arrays[0]).mean(axis=1)}, index=era.index)
            w.loc[~valid,:] = np.nan
            d = forecast(case.zone,family,case.weather_model).merge(
                forecast(case.zone,family,case.gfs_control),on=KEYS,validate='one_to_one',suffixes=('','_gfs'))
            assert np.allclose(d.actual_mw,d.actual_mw_gfs,equal_nan=True)
            d = d.dropna(subset=['actual_mw','forecast_mw','forecast_mw_gfs'])
            before = len(d)
            d = d.join(w,on='timestamp').dropna(subset=list(w.columns)).copy()
            d['power_candidate_ae'] = (d.forecast_mw-d.actual_mw).abs()
            d['power_gfs_ae'] = (d.forecast_mw_gfs-d.actual_mw).abs()
            d['sector'] = (np.floor((d.reference_direction+15)/30).astype(int)%12)*30
            d['zone'] = case.zone
            d['weather_model'] = case.weather_model
            frames.append(d[['cutoff_utc','timestamp','zone','weather_model','reference_direction','sector',
                             'direction_candidate_ae','direction_gfs_ae','power_candidate_ae','power_gfs_ae']])
            audit.append(dict(family=family,zone=case.zone,weather_model=case.weather_model,reference_points=','.join(points),
                              power_rows=before,direction_valid_rows=len(d),excluded=before-len(d)))
        hourly = pd.concat(frames,ignore_index=True)
        hourly.to_parquet(DEST/f'matched_direction_samples_{family}.parquet',index=False)
        for (model,sector), g in hourly.groupby(['weather_model','sector']):
            row = dict(family=family,weather_model=model,direction=sector,n=len(g),origins=g.cutoff_utc.nunique(),zones=g.zone.nunique())
            for kind in ['power','direction']:
                a,b = g[f'{kind}_candidate_ae'].mean(),g[f'{kind}_gfs_ae'].mean()
                row.update({f'{kind}_mae':a,f'{kind}_gfs_mae':b,f'{kind}_mae_change_pct':100*(a/b-1) if b>0 else np.nan})
            row['plotted'] = row['n']>=100 and row['origins']>=10
            pooled_rows.append(row)
        print(f'{family}: {len(hourly):,} matched samples',flush=True)
    pd.DataFrame(audit).to_csv(DEST/'direction_support_audit.csv',index=False)
    data = pd.DataFrame(pooled_rows)
    data.to_csv(DEST/'direction_sector_mae_changes.csv',index=False)
    return data


def add_size_legend(fig, ax, scale, y=.025):
    counts = [1000,5000,10000]
    handles = [ax.scatter([],[],s=n*scale,c='#777777',alpha=.7,label=f'{n:,} samples') for n in counts]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,y),ncol=3,frameon=False)


def plots(data):
    shown = data[data.plotted]
    scale = 600/shown.n.max()
    bottom = min(-18,float(shown.power_mae_change_pct.min())-3)
    for family in ['timesfm3','timestral']:
        fig, axes = plt.subplots(2,4,figsize=(17,8.5),sharex=True,sharey=True)
        for ax,model,color in zip(axes.flat,ORDER[1:],COLORS[1:]):
            d = shown[shown.family.eq(family)&shown.weather_model.eq(model)]
            ax.axhline(0,color='#555555',lw=1)
            ax.grid(alpha=.18)
            inside = d[d.power_mae_change_pct<=10]
            ax.scatter(inside.direction,inside.power_mae_change_pct,s=inside.n*scale,c=color,alpha=.8,
                       edgecolors='white',linewidths=.6,zorder=3)
            for r in d[d.power_mae_change_pct>10].itertuples():
                ax.scatter(r.direction,9.3,s=r.n*scale,c=color,marker='^',zorder=4)
                ax.annotate(f'{r.power_mae_change_pct:.1f}%',(r.direction,9.3),xytext=(0,-15),
                            textcoords='offset points',ha='center',fontsize=8,color=color)
            ax.set_ylim(bottom,10)
            ax.set_xlim(-15,345)
            ax.set_xticks(TICKS[:-1],COMPASS[:-1])
            ax.set_title(WEATHER_LABELS[model],fontsize=13)
        fig.suptitle(f'{family}: power MAE change by wind direction, pooled bidding zones',fontsize=18,y=.98)
        fig.supxlabel('ERA5 100 m wind direction · 30° compass sectors',y=.14)
        fig.supylabel('Offshore generation MAE change versus GFS (%)',x=.01)
        add_size_legend(fig,axes.flat[0],scale,.025)
        fig.subplots_adjust(left=.075,right=.985,top=.88,bottom=.22,hspace=.28,wspace=.14)
        save(fig,f'{family}_pooled_direction_bubbles_by_model')
    d2 = shown[shown.weather_model.eq('icon_d2')]
    scale = 350/d2.n.max()
    fig,axes = plt.subplots(1,2,figsize=(13,6.2),sharex=True,sharey=True)
    for ax,family in zip(axes,['timesfm3','timestral']):
        d = d2[d2.family.eq(family)].sort_values('direction')
        for metric,color,label in [('direction','#0072B2','Wind-direction MAE'),('power','#D55E00','Generation MAE')]:
            ax.plot(d.direction,d[f'{metric}_mae_change_pct'],color=color,alpha=.5,lw=1)
            ax.scatter(d.direction,d[f'{metric}_mae_change_pct'],s=d.n*scale,color=color,alpha=.85,
                       label=label,zorder=3,edgecolors='white',linewidths=.5)
        ax.axhline(0,color='#555555',lw=.8)
        ax.grid(alpha=.15)
        ax.set_xticks(TICKS[:-1],COMPASS[:-1])
        ax.set_title(family,fontsize=14)
        ax.set_xlabel('ERA5 100 m direction · 30° sectors')
    axes[0].set_ylabel('MAE change versus GFS (%)')
    axes[1].legend(loc='best',frameon=False)
    fig.suptitle('ICON-D2: wind-direction and generation MAE changes on matched samples',fontsize=15,y=.98)
    add_size_legend(fig,axes[0],scale,.01)
    fig.tight_layout(rect=[0,.14,.99,.92])
    save(fig,'icon_d2_weather_vs_power_mae_by_direction')


def main():
    DEST.mkdir(exist_ok=True)
    assert np.allclose(angular_error(np.array([359,1,0]),np.array([1,359,180])),[2,2,180])
    scores = pd.read_csv(BASE/'downstream_matched_vs_gfs.csv',dtype={'year':str})
    scores = scores[scores.family.isin(['timesfm3','timestral']) & scores.year.eq('2024-2025') & scores.role.eq('forecast_candidate')
                    & scores.both_series_complete & scores.zone.isin(FIGURE_ZONES)].copy()
    plt.rcParams.update({'font.size':11,'pdf.fonttype':42})
    overall_plots(scores)
    plots(direction_bins(scores))
    (DEST/'METHODS.md').write_text('''# Wind-direction equivalents of speed comparisons

All figures cover available 2024–2025 samples, excluding NL and ES. MAE change = 100 × (candidate MAE / matched GFS MAE − 1). Negative values indicate lower error. Wind direction MAE uses pointwise shortest angular errors in [0,180] degrees against ERA5 before averaging; it never subtracts directions linearly.

Overall direction-versus-power scatter plots include all completed pairs and reuse the weather comparison's pairwise-matched ERA5 point-hour metric. Their weather and generation evaluation hours may differ, as in the speed counterparts. GFS is the origin. Generation MAEs use spatially matched GFS controls. Shape and colour order follows the speed figures.

Direction-sector bubble figures retain the same selection as the speed figures: only model–zone combinations with lower overall power MAE than GFS. All valid hourly outcomes from those combinations are retained, including locally worse sectors. Sectors have width 30 degrees and are centred at 0,30,...330; the north sector wraps 345–15 degrees. They are defined by the circular mean ERA5 direction over reference points available in that candidate's spatial support. Zero sine/cosine norms and circular means with resultant length below 0.1 are excluded. Errors remain pointwise, not errors of spatially averaged directions. Low-speed hours are retained; direction is less physically informative near calm conditions.

Each sector's generation score is the ratio of pooled absolute MW errors, not the average of percentages. Larger-generation zones therefore contribute more to the power-error ratio. Area is proportional to matched zone/origin/forecast-hour sample count, with a common scale across both family bubble figures. A sample is not an independent storm event. Bins require 100 samples and 10 distinct origins. The upper limit is +10%; values beyond it are shown by labelled triangles. The lower limit includes all negative values. No small explanatory footer is added to the figures, following the requested style.

The ICON-D2 comparison uses identical direction-valid samples for weather and power metrics in each sector. Lines connect sector centres as visual guides. Raw matched samples, full sector results and coverage exclusions are saved beside the figures. These are conditional retrospective associations, not causal estimates. ERA5 is a reanalysis proxy; forecast vintage remains unverified. No model inference was rerun.
''')
    print(DEST)


if __name__ == '__main__':
    main()
