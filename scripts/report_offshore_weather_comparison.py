"""Build matched comparisons and an explicit completion report from atomic outputs."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from compare_offshore_weather_models import OUT, ZONES, FAMILIES, GFS, save_json

KEYS=['cutoff_utc','timestamp','horizon']
FIGURE_ZONES=[zone for zone in ZONES if zone!='NL']
WEATHER_LABELS={'arome_france':'AROME France','dmi_harmonie_arome_europe':'DMI HARMONIE',
    'icon_d2':'ICON-D2','icon_eu':'ICON-EU','icon_global':'ICON Global',
    'knmi_harmonie_arome_netherlands':'KNMI HARMONIE',
    'meteofrance_arome_france_hd':'AROME France HD',
    'meteofrance_arpege_europe':'ARPEGE Europe','ncep_gfs_global':'GFS Global'}


def metrics(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    good=np.isfinite(y)&np.isfinite(p);y,p=y[good],p[good]
    if not len(y):return dict(n=0,mae=np.nan,rmse=np.nan,bias=np.nan,r2=np.nan)
    err=p-y;den=((y-y.mean())**2).sum()
    return dict(n=len(y),mae=np.abs(err).mean(),rmse=np.sqrt(np.mean(err**2)),bias=err.mean(),r2=1-np.sum(err**2)/den if den else np.nan)


def year_groups(d):
    yield '2024-2025',d
    for year,g in d.groupby(d.timestamp.dt.year):yield str(year),g


def weather_comparison(manifest):
    rows=[]
    for zone in ZONES:
        era=pd.read_parquet(OUT/'prepared'/f'{zone}__era5.parquet')
        gfs=pd.read_parquet(OUT/'prepared'/f'{zone}__{GFS}.parquet')
        for item in [i for i in manifest if i['zone']==zone and i['role']=='forecast_candidate']:
            d=pd.read_parquet(OUT/'prepared'/f'{zone}__{item["weather_model"]}.parquet')
            pts=[p for p in item['points'] if f'speed_p{p}' in era]
            if not pts:continue
            cols=[f'{f}_p{p}' for f in ['speed','sin','cos'] for p in pts]
            valid=d[cols].notna().all(axis=1)&era[cols].notna().all(axis=1)&gfs[cols].notna().all(axis=1)&d.index.year.isin([2024,2025])
            for year in ['2024-2025','2024','2025']:
                mask=valid & (True if year=='2024-2025' else d.index.year==int(year))
                x=d.loc[mask,[f'speed_p{p}' for p in pts]].to_numpy();y=era.loc[mask,[f'speed_p{p}' for p in pts]].to_numpy();b=gfs.loc[mask,[f'speed_p{p}' for p in pts]].to_numpy()
                if not x.size:continue
                candidate=metrics(y.ravel(),x.ravel());base=metrics(y.ravel(),b.ravel())
                rows.append(dict(zone=zone,weather_model=item['weather_model'],year=year,points=','.join(map(str,pts)),
                    n_hours=int(mask.sum()),n_point_hours=x.size,rmse=candidate['rmse'],mae=candidate['mae'],bias=candidate['bias'],
                    gfs_rmse=base['rmse'],gfs_mae=base['mae'],rmse_change_pct=100*(candidate['rmse']/base['rmse']-1)))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'weather_matched_vs_gfs.csv',index=False)
    return frame


def main():
    manifest=json.loads((OUT/'manifest.json').read_text())
    completion,frames,rawmetrics=[],{},[]
    for item in manifest:
        for family in FAMILIES:
            name=f'{family}__{item["zone"]}__{item["weather_model"]}'
            folder=OUT/'forecasts'/name
            files=list(folder.glob('*.parquet'))
            status=OUT/'status'/f'{name}.json'
            info=json.loads(status.read_text()) if status.exists() else {}
            eligible=info.get('eligible')
            saved_origins=(pq.read_table([str(p) for p in files], columns=['cutoff_utc']).to_pandas().cutoff_utc.nunique() if files else 0)
            complete=eligible is not None and saved_origins==eligible and not info.get('limited_run',False)
            completion.append(dict(zone=item['zone'],weather_model=item['weather_model'],family=family,role=item['role'],
                saved_cutoffs=int(saved_origins),eligible_cutoffs=eligible,excluded_cutoffs=info.get('excluded'),complete=complete))
            if not files:continue
            d=pq.read_table([str(p) for p in files]).to_pandas()
            assert not d.duplicated(KEYS).any(),name
            d=d[d.timestamp.dt.year.isin([2024,2025])].copy()
            d['series_complete']=complete
            frames[(item['zone'],family,item['weather_model'])]=d
            for year,g in year_groups(d):
                for method,column in [(family,'forecast_mw'),('TSO','tso_forecast_mw'),('Persistence','persistence_mw')]:
                    rawmetrics.append(dict(zone=item['zone'],weather_model=item['weather_model'],family=method,year=year,
                        evaluation_scope=family,series_complete=complete,role=item['role'],cutoffs=g.cutoff_utc.nunique(),**metrics(g.actual_mw,g[column])))
    progress=pd.DataFrame(completion);progress.to_csv(OUT/'run_completion.csv',index=False)
    pd.DataFrame(rawmetrics).to_csv(OUT/'downstream_metrics_available_rows.csv',index=False)
    pairs,relations=[],[]
    for item in manifest:
        if item['role'] not in ['forecast_candidate','reanalysis_reference']:continue
        zone,weather=item['zone'],item['weather_model']
        full=next(i for i in manifest if i['zone']==zone and i['weather_model']==GFS)
        control=GFS if item['points']==full['points'] else GFS+'__points_'+'-'.join(map(str,item['points']))
        for family in FAMILIES:
            key=(zone,family,weather)
            if key not in frames or (zone,family,control) not in frames:continue
            d=frames[key];base=frames[(zone,family,control)]
            joined=d.merge(base[KEYS+['forecast_mw','actual_mw','series_complete']],on=KEYS,validate='one_to_one',suffixes=('','_gfs'))
            valid=np.isfinite(joined.actual_mw)&np.isfinite(joined.actual_mw_gfs)
            joined=joined[valid]
            if not len(joined):continue
            assert np.allclose(joined.actual_mw,joined.actual_mw_gfs,atol=1e-6)
            for year,g in year_groups(joined):
                a,b=metrics(g.actual_mw,g.forecast_mw),metrics(g.actual_mw,g.forecast_mw_gfs)
                daily=g.assign(delta=np.abs(g.forecast_mw-g.actual_mw)-np.abs(g.forecast_mw_gfs-g.actual_mw)).groupby('cutoff_utc').delta.mean().to_numpy()
                # Moving-block bootstrap of daily paired losses preserves short serial dependence.
                rng=np.random.default_rng(42);boots=[];n=len(daily)
                if n>=14:
                    for _ in range(500):
                        starts=rng.integers(0,n,size=int(np.ceil(n/7)))
                        idx=np.concatenate([(s+np.arange(7))%n for s in starts])[:n]
                        boots.append(daily[idx].mean())
                pairs.append(dict(zone=zone,weather_model=weather,family=family,year=year,role=item['role'],points=','.join(map(str,item['points'])),
                    gfs_control=control,n=a['n'],cutoffs=g.cutoff_utc.nunique(),mae=a['mae'],rmse=a['rmse'],r2=a['r2'],bias=a['bias'],
                    gfs_mae=b['mae'],gfs_rmse=b['rmse'],mae_change_pct=100*(a['mae']/b['mae']-1) if b['mae'] else np.nan,
                    tso_mae=metrics(g.actual_mw,g.tso_forecast_mw)['mae'],persistence_mae=metrics(g.actual_mw,g.persistence_mw)['mae'],
                    paired_daily_mae_delta=float(daily.mean()),delta_ci025=np.quantile(boots,.025) if boots else np.nan,
                    delta_ci975=np.quantile(boots,.975) if boots else np.nan,
                    both_series_complete=bool(g.series_complete.all() and g.series_complete_gfs.all())))
            # Associations with ERA5 errors, evaluated on the same power forecast rows.
            weatherframe=pd.read_parquet(OUT/'prepared'/f'{zone}__{weather}.parquet')
            era=pd.read_parquet(OUT/'prepared'/f'{zone}__era5.parquet')
            pts=[p for p in item['points'] if f'speed_p{p}' in era]
            cols=[f'speed_p{p}' for p in pts]
            if not cols:continue
            speed_delta=(weatherframe[cols]-era[cols]).mean(axis=1,skipna=False)
            errors=pd.DataFrame({'timestamp':speed_delta.index,'weather_speed_bias':speed_delta.values,
                                 'weather_speed_abs_error':(weatherframe[cols]-era[cols]).abs().mean(axis=1,skipna=False).values})
            e=joined.merge(errors,on='timestamp',validate='many_to_one').dropna(subset=['weather_speed_bias','weather_speed_abs_error'])
            e['power_error']=e.forecast_mw-e.actual_mw;e['power_abs_error']=abs(e.power_error)
            for year,g in year_groups(e):
                if len(g)<48:continue
                relations.append(dict(zone=zone,weather_model=weather,family=family,year=year,n=len(g),
                    signed_pearson=g.power_error.corr(g.weather_speed_bias),
                    absolute_spearman=g.power_abs_error.corr(g.weather_speed_abs_error,method='spearman'),
                    interpretation='association only; ERA5 proxy, no causal identification'))
    paired=pd.DataFrame(pairs);paired.to_csv(OUT/'downstream_matched_vs_gfs.csv',index=False)
    pd.DataFrame(relations).to_csv(OUT/'weather_power_error_associations.csv',index=False)
    weather=weather_comparison(manifest)
    complete=int(progress.complete.sum());total=len(progress)
    lines=['# Offshore weather-model comparison, 2024–2025','',
        f'Status: {complete}/{total} model/zone/weather configurations complete. Generated {pd.Timestamp.now(tz="Europe/Brussels").isoformat()}.',
        '', 'This is a retrospective covariate comparison. Forecast issue times, selected API endpoint, native wind-speed units, and as-of availability are not supplied. No operational day-ahead skill or causal effect is established.',
        '', '## Inputs and safeguards','',
        '- '+', '.join(ZONES)+' offshore only. NL and ES are excluded from this publication.',
        '- Daily 18:00 Brussels origins; 24-hour horizon. Scores use UTC delivery years 2024–2025. The preceding Dec 31 origin supplies early Jan 1 hours. DST can produce a one-hour overlap/gap; origins remain distinct evaluation keys.',
        '- Keep each weather model inside its supplied spatial coverage. Compare against GFS on the same point subset and exact origin/delivery keys. Compare weather against ERA5 only where both cover a point.',
        '- Exclude ENTSO-E Actual Consumption from generation. Prefer Actual Aggregated over overlapping legacy labels. Fill missing observations from the existing legacy generation files where available; never interpolate test actuals.',
        '- Historical target gaps up to 48 hours are interpolated inside the context only. Covariate gaps up to 3 hours are interpolated within context/future separately; longer missing blocks exclude the window. This is a documented stricter covariate policy than the archived experiments.',
        '- NL ERA5 point 4 has conflicting duplicate series and is excluded. The supplied CSV also excludes FR ERA5 point 4, even though parquet values exist; the exclusion is honored.',
        '- Preserve supplied 100 m values, including already estimated columns. Use log-height interpolation between positive 80/120 m speeds when 100 m is absent. With one height, use U100=Uh*(100/h)^0.11. Direction uses circular interpolation or the available height. No second conversion is applied to supplied 100 m.',
        '- Constant supplied 100 m/80 m or 100 m/120 m ratios are flagged in supplied_100m_conversion_audit.csv; their original estimation method is not documented. Speed units remain provisional until the API request is identified.',
        '', '## Frozen model settings','',
        '| Family | Context hours | Settings/source |','|---|---:|---|',
        '| Chronos2 | 2160 | Archived best offshore weather + TSO case, median, independent batch items; amazon/chronos-2 |',
        '| TimesFM3 | 2208 | Saved offline notebook, weather + TSO, make_positive and use_znorm |',
        '| T0 gamma | 2208 | Pinned archived revision; median, trim, symmetric averaging, nonnegative and integer snapping |',
        '| Timestral | 2208 | Pinned archived revision; median; float64 statistics on CPU, compiled neural inference on MPS |',
        '| XGBoost BE/DE/FR | 720 training + 168 lag warmup | Archived 80 trees, depth 2, eta .06, subsample/column .8, lambda 10; recursive lags |',
        '| XGBoost NL/DK1/DK2 | 720 input hours | Archived 120 trees, depth 4, eta .05, subsample/column .9, lambda 1; fixed past lags, matching original notebook |',
        '| Ridge | 2208 | Supplementary dashboard baseline: standardize, alpha 10, calendar + weather + TSO, 65% Ridge + 35% TSO. No archived offshore Ridge optimum exists |',
        '', 'Archived best variants were selected on 2024–2025 outcomes; these are frozen retrospective choices, not an untouched model-selection holdout. Historical family scores have different targets/coverage/origins and must not be ranked against the new matched results.',
        '', '## Reading the outputs','',
        '- run_completion.csv: completion for every expected configuration. Missing/partial cells are not completed annual results.',
        '- downstream_matched_vs_gfs.csv: annual and pooled MAE/RMSE/R², matched TSO/persistence, paired daily-loss change and 7-day block-bootstrap interval. Negative MAE change favors the candidate. Each pair can cover different dates, so do not turn pairwise rows into an unmatched global leaderboard.',
        '- weather_matched_vs_gfs.csv: speed differences against ERA5 on identical hours/points for each candidate and GFS. ERA5 is a reanalysis proxy, and differing model grid cells add representativeness error.',
        '- weather_power_error_associations.csv: signed and absolute error associations; these do not identify upstream causation.',
        '', '## Weather comparison against ERA5','',
        'Candidate and GFS are evaluated on identical weather hours/points within each row. Units are as supplied. These weather scores do not measure operational lead-time forecast skill.','',
        '| Zone | Lowest matched speed RMSE candidate | RMSE | GFS RMSE on same rows | Change |','|---|---|---:|---:|---:|']
    for zone in ZONES:
        subset=weather[(weather.zone==zone)&(weather.year=='2024-2025')&weather.weather_model.ne(GFS)]
        if len(subset):
            r=subset.sort_values('rmse').iloc[0]
            lines.append(f'| {zone} | {r.weather_model} | {r.rmse:.3f} | {r.gfs_rmse:.3f} | {r.rmse_change_pct:+.1f}% |')
    lines+=['','The displayed candidates can have different temporal/spatial coverage. Consult n_hours and points before comparing rows.','',
        'Sources: [Open-Meteo historical forecast API](https://open-meteo.com/en/docs/historical-forecast-api) describes stitched initial forecast hours and recommends individual runs for lead-time evaluation. [NREL offshore wind assessment](https://www.nrel.gov/docs/fy14osti/60573.pdf) discusses offshore shear and its dependence on stability; alpha .11 here is a fallback assumption, not an observed site profile.']
    if (OUT/'high_wind_alignment/REPORT.md').exists():
        lines+=['','## High-wind follow-up analysis','',
            'See [the high-wind error alignment report](high_wind_alignment/REPORT.md) for direct r versus forecast-R² checks, matched high-wind weather/generation errors, grid-level checks, bootstrap intervals and MAE contributions by wind regime. This is a post-hoc analysis of saved forecasts; no inference was rerun.']
    if (OUT/'weather_skill_and_bias_figures/REPORT.md').exists():
        lines+=['','## Direct weather verification and bias scatter plots','',
            'See [the weather-skill and bias figure gallery](weather_skill_and_bias_figures/REPORT.md) for all-model ERA5 calibration panels, RMSE/R² overviews, matched GFS/ICON hourly-error and mean-bias scatter plots, and the cubic resource proxy. PNG and PDF versions are supplied.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    plot_comparison_figures(weather,paired)
    save_json(OUT/'completion_summary.json',dict(complete=complete,total=total,all_complete=complete==total,generated=pd.Timestamp.now(tz='UTC')))
    print(f'Report updated: {complete}/{total} configurations complete',flush=True)


def plot_comparison_figures(weather=None,paired=None):
    """Refresh comparison heatmaps; NL is outside the requested figure scope."""
    if weather is None:
        weather=pd.read_csv(OUT/'weather_matched_vs_gfs.csv',dtype={'year':str})
    if paired is None:
        paired=pd.read_csv(OUT/'downstream_matched_vs_gfs.csv',dtype={'year':str})
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pooled=weather[weather.year=='2024-2025']
    matrix=pooled.pivot(index='weather_model',columns='zone',values='rmse_change_pct').reindex(columns=FIGURE_ZONES)
    fig,ax=plt.subplots(figsize=(10,6));data=matrix.to_numpy();im=ax.imshow(data,cmap='RdYlGn_r',vmin=-30,vmax=30,aspect='auto')
    ax.set_xticks(range(len(matrix.columns)),matrix.columns);ax.set_yticks(range(len(matrix)),[WEATHER_LABELS.get(m,m) for m in matrix.index])
    for (i,j),value in np.ndenumerate(data):
        if np.isfinite(value):ax.text(j,i,f'{value:+.1f}%',ha='center',va='center',fontsize=9)
    ax.set_title('Weather speed RMSE change versus GFS on matched hours/points\nERA5 reference · retrospective · pairwise coverage varies')
    fig.colorbar(im,ax=ax,label='RMSE change (%)');fig.tight_layout();fig.savefig(OUT/'weather_rmse_change_vs_gfs.png',dpi=160);plt.close(fig)
    if len(paired):
        for family in FAMILIES:
            subset=paired[(paired.family==family)&(paired.year=='2024-2025')&paired.both_series_complete&paired.role.eq('forecast_candidate')]
            if subset.empty:continue
            matrix=subset.pivot(index='weather_model',columns='zone',values='mae_change_pct').reindex(columns=FIGURE_ZONES)
            fig,ax=plt.subplots(figsize=(10,6));data=matrix.to_numpy()
            im=ax.imshow(data,cmap='RdYlGn_r',vmin=-10,vmax=10,aspect='auto')
            ax.set_xticks(range(len(matrix.columns)),matrix.columns);ax.set_yticks(range(len(matrix)),[WEATHER_LABELS.get(m,m) for m in matrix.index])
            for (i,j),value in np.ndenumerate(data):
                if np.isfinite(value):ax.text(j,i,f'{value:+.1f}%',ha='center',va='center',fontsize=9)
            ax.set_title(f'{family}: power MAE change versus GFS on matched origins/points\nCompleted pairs only · pairwise coverage varies · retrospective')
            fig.colorbar(im,ax=ax,label='MAE change (%)');fig.tight_layout()
            fig.savefig(OUT/f'power_mae_change_vs_gfs_{family}.png',dpi=160)
            fig.savefig(OUT/f'power_mae_change_vs_gfs_{family}.pdf');plt.close(fig)


if __name__=='__main__':main()
