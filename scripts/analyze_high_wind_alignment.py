"""Post-hoc, matched-hour weather/power error analysis; no inference is rerun.

ERA5 defines wind regimes independently of forecast weather. Positive error always
means forecast minus reference/actual. Correlation r and forecast R2 are separate.
"""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from compare_offshore_weather_models import OUT as BASE, ZONES, FAMILIES, GFS

OUT=BASE/'high_wind_alignment'
MODELS=[GFS,'icon_eu','icon_global']
LABELS={GFS:'GFS','icon_eu':'ICON-EU','icon_global':'ICON Global'}
KEYS=['cutoff_utc','timestamp','horizon']
EDGES=[0,5,10,15,20,25,np.inf]
BIN_LABELS=['0–5','5–10','10–15','15–20','20–25','≥25']
BOOTSTRAPS=1000


def score(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    keep=np.isfinite(y)&np.isfinite(p);y,p=y[keep],p[keep]
    if not len(y):return dict(n=0,bias=np.nan,mae=np.nan,rmse=np.nan,r=np.nan,r2=np.nan)
    e=p-y;den=np.sum((y-y.mean())**2)
    return dict(n=len(y),bias=e.mean(),mae=np.abs(e).mean(),rmse=np.sqrt(np.mean(e**2)),
                r=np.corrcoef(y,p)[0,1] if np.std(y)>0 and np.std(p)>0 else np.nan,
                r2=1-np.sum(e**2)/den if den>0 else np.nan)


def correlation(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    valid=np.isfinite(x)&np.isfinite(y);x,y=x[valid],y[valid]
    return float(np.corrcoef(x,y)[0,1]) if len(x)>2 and np.std(x)>0 and np.std(y)>0 else np.nan


def regimes(frame, p90):
    ref=frame.era5_speed
    yield 'all',np.ones(len(frame),dtype=bool)
    for lo,hi,label in zip(EDGES[:-1],EDGES[1:],BIN_LABELS):
        yield label,(ref>=lo)&(ref<hi)
    yield 'high_15plus',ref>=15
    yield 'extreme_20plus',ref>=20
    yield 'p90_2023',ref>=p90
    if 'era5_max' in frame:yield 'any_point_15plus',frame.era5_max>=15
    if f'speed_{GFS}' in frame:yield 'gfs_selected_15plus',frame[f'speed_{GFS}']>=15


def bootstrap_means(frame, values, eligible_cutoffs):
    """Calendar 7-day block bootstrap of sums/counts, retaining zero-event days.

    Unlike bootstrapping daily means, this weights hours equally. Missing hours
    and unequal event counts remain in their daily calendar blocks.
    """
    if frame.cutoff_utc.nunique()<10:return {}
    dates=pd.to_datetime(frame.cutoff_utc,utc=True).dt.floor('D')
    calendar=pd.date_range(pd.Timestamp(min(eligible_cutoffs)).floor('D'),
                           pd.Timestamp(max(eligible_cutoffs)).floor('D'),freq='D')
    table=pd.DataFrame(values,index=frame.index)
    table['_n']=1
    daily=table.groupby(dates).sum().reindex(calendar,fill_value=0)
    n=len(daily)
    rng=np.random.default_rng(20261103)
    starts=rng.integers(0,n,size=(BOOTSTRAPS,int(np.ceil(n/7))))
    indices=((starts[:,:,None]+np.arange(7))%n).reshape(BOOTSTRAPS,-1)[:,:n]
    counts=daily['_n'].to_numpy()[indices].sum(axis=1)
    valid=counts>0
    output={}
    for name in values:
        sampled=daily[name].to_numpy()[indices].sum(axis=1)[valid]/counts[valid]
        output[name]=(float(np.quantile(sampled,.025)),float(np.quantile(sampled,.975)))
    return output


def load_forecasts(zone,family,model):
    folder=BASE/'forecasts'/f'{family}__{zone}__{model}'
    files=sorted(folder.glob('*.parquet'))
    cols=KEYS+['forecast_mw','actual_mw','tso_forecast_mw']
    if not files:raise ValueError(f'No saved forecasts: {folder}')
    d=pq.read_table([str(p) for p in files],columns=cols).to_pandas()
    if d.duplicated(KEYS).any():raise ValueError(f'Duplicate keys: {folder}')
    return d[d.timestamp.dt.year.isin([2024,2025])].copy()


def inventory_analysis():
    d=pd.read_csv(BASE/'downstream_matched_vs_gfs.csv')
    d=d[d.role.eq('forecast_candidate')&d.weather_model.ne(GFS)].copy()
    d['mae_improves']=d.mae_change_pct<0
    d['daily_loss_ci_favors_candidate']=d.delta_ci975<0
    d.to_csv(OUT/'all_weather_power_comparisons_review.csv',index=False)
    pooled=d[d.year.astype(str).eq('2024-2025')].copy()
    summary=pooled.groupby('weather_model').agg(comparisons=('mae_change_pct','size'),
        wins=('mae_improves','sum'),median_mae_change_pct=('mae_change_pct','median'),
        ci_favors_candidate=('daily_loss_ci_favors_candidate','sum')).reset_index()
    summary['losses_or_ties']=summary.comparisons-summary.wins
    summary.to_csv(OUT/'weather_model_power_win_counts.csv',index=False)
    for model in ['icon_eu','icon_global']:
        g=pooled[pooled.weather_model.eq(model)]
        g.pivot(index='family',columns='zone',values='mae_change_pct').reindex(columns=ZONES).to_csv(OUT/f'{model}_overall_mae_change_matrix.csv')
    return summary,pooled


def weather_frames(zone):
    era=pd.read_parquet(BASE/'prepared'/f'{zone}__era5.parquet')
    models={m:pd.read_parquet(BASE/'prepared'/f'{zone}__{m}.parquet') for m in MODELS}
    cols=[c for c in era if c.startswith('speed_p') and all(c in d for d in models.values())]
    good=era[cols].notna().all(axis=1)
    for d in models.values():good &= d[cols].notna().all(axis=1)
    w=pd.DataFrame(index=era.index)
    w['era5_speed']=era[cols].mean(axis=1,skipna=False)
    w['era5_max']=era[cols].max(axis=1,skipna=False)
    for m,d in models.items():w[f'speed_{m}']=d[cols].mean(axis=1,skipna=False)
    p90=float(w.loc[good&(w.index.year==2023),'era5_speed'].quantile(.9))
    w=w.loc[good&w.index.year.isin([2024,2025])].copy()
    w['timestamp']=w.index
    return era,models,cols,w.reset_index(drop=True),p90


def all_model_weather_analysis():
    """Separate native-coverage comparisons from a restricted common-support rank."""
    manifest=json.loads((BASE/'manifest.json').read_text())
    pairwise,common=[] ,[]
    for zone in ZONES:
        era=pd.read_parquet(BASE/'prepared'/f'{zone}__era5.parquet')
        entries=[i for i in manifest if i['zone']==zone and i['role']=='forecast_candidate']
        frames={i['weather_model']:pd.read_parquet(BASE/'prepared'/f'{zone}__{i["weather_model"]}.parquet') for i in entries}
        for model,d in frames.items():
            cols=[c for c in era if c.startswith('speed_p') and c in d and c in frames[GFS]]
            good=era[cols].notna().all(axis=1)&d[cols].notna().all(axis=1)&frames[GFS][cols].notna().all(axis=1)&era.index.year.isin([2024,2025])
            ref=era[cols].mean(axis=1,skipna=False)
            candidate=d[cols].mean(axis=1,skipna=False)
            base=frames[GFS][cols].mean(axis=1,skipna=False)
            for year in ['2024-2025','2024','2025']:
                mask=good&(True if year=='2024-2025' else era.index.year==int(year))
                for regime,test in [('all',mask),('high_15plus',mask&ref.ge(15))]:
                    if not test.any():continue
                    a,b=score(ref[test],candidate[test]),score(ref[test],base[test])
                    pairwise.append(dict(zone=zone,weather_model=model,year=year,regime=regime,
                        points=','.join(c.split('_p')[-1] for c in cols),**a,gfs_r=b['r'],gfs_r2=b['r2'],
                        gfs_rmse=b['rmse'],gfs_bias=b['bias'],rmse_change_pct=100*(a['rmse']/b['rmse']-1) if b['rmse'] else np.nan))
        cols=[c for c in era if c.startswith('speed_p') and all(c in d for d in frames.values())]
        good=era[cols].notna().all(axis=1)&era.index.year.isin([2024,2025])
        for d in frames.values():good &= d[cols].notna().all(axis=1)
        ref=era[cols].mean(axis=1,skipna=False)
        for regime,test in [('all',good),('high_15plus',good&ref.ge(15))]:
            for model,d in frames.items():
                if not test.any():continue
                common.append(dict(zone=zone,weather_model=model,regime=regime,
                    points=','.join(c.split('_p')[-1] for c in cols),n_models=len(frames),
                    first_timestamp=str(era.index[test].min()),last_timestamp=str(era.index[test].max()),
                    **score(ref[test],d.loc[test,cols].mean(axis=1,skipna=False))))
    pairwise=pd.DataFrame(pairwise)
    pairwise.to_csv(OUT/'weather_all_models_matched_calibration.csv',index=False)
    common=pd.DataFrame(common)
    common['rmse_rank']=common.groupby(['zone','regime']).rmse.rank(method='min')
    common['r_rank']=common.groupby(['zone','regime']).r.rank(ascending=False,method='min')
    common.to_csv(OUT/'weather_all_models_common_support_rankings.csv',index=False)


def grid_level_alignment():
    """Check the four grid-specific hypotheses without averaging their wind errors."""
    rows=[]
    pooled={}
    for zone in ZONES:
        era,models,cols,_,_=weather_frames(zone)
        for col in cols:
            point=int(col.split('_p')[-1])
            w=pd.DataFrame({'timestamp':era.index,'point_reference':era[col].to_numpy(),
                **{f'point_speed_{m}':models[m][col].to_numpy() for m in MODELS}})
            valid=w.timestamp.dt.year.isin([2024,2025])&w.drop(columns='timestamp').notna().all(axis=1)
            w=w.loc[valid]
            if zone!='PT':pooled.setdefault(point,[]).append(w)
            for family in FAMILIES:
                d=pd.read_parquet(OUT/f'matched_hours__{zone}__{family}.parquet')
                d=d.merge(w,on='timestamp',validate='many_to_one')
                eligible=sorted(d.cutoff_utc.unique())
                for year,g in [('2024-2025',d)]+[(str(y),q) for y,q in d.groupby(d.timestamp.dt.year)]:
                    for threshold in [15,20]:
                        q=g[g.point_reference.ge(threshold)]
                        if not len(q):continue
                        for model in MODELS:
                            we=q[f'point_speed_{model}']-q.point_reference
                            pe=q[f'pe_{model}']
                            row=dict(zone=zone,family=family,point=point,weather_model=model,year=year,
                                reference_speed_threshold=threshold,n=len(q),cutoffs=q.cutoff_utc.nunique(),
                                weather_bias=we.mean(),power_bias_mw=pe.mean(),power_mae_mw=pe.abs().mean(),
                                signed_error_r=correlation(we,pe),
                                both_under_fraction=((we<0)&(pe<0)).mean(),
                                weather_under_fraction=(we<0).mean(),power_under_fraction=(pe<0).mean())
                            if (year=='2024-2025' and threshold==15 and model==GFS and we.mean()<0):
                                ci=bootstrap_means(q,{'weather_bias':we,'power_bias_mw':pe},eligible)
                                for name,(lo,hi) in ci.items():row[name+'_ci025']=lo;row[name+'_ci975']=hi
                            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'grid_specific_high_wind_power_alignment.csv',index=False)
    summary=[]
    for point,parts in pooled.items():
        d=pd.concat(parts,ignore_index=True)
        for regime,mask in [('all',np.ones(len(d),bool)),('high_15plus',d.point_reference.ge(15))]:
            g=d.loc[mask]
            for model in MODELS:
                slope,intercept=np.polyfit(g[f'point_speed_{model}'],g.point_reference,1)
                summary.append(dict(scope='original six zones, pooled available hour-points; excludes PT/ES',
                    point=point,weather_model=model,regime=regime,**score(g.point_reference,g[f'point_speed_{model}']),
                    era5_on_model_slope=slope,era5_on_model_intercept=intercept))
    pd.DataFrame(summary).to_csv(OUT/'original_six_zone_grid_calibration.csv',index=False)


def decompose_mae_changes():
    d=pd.read_csv(OUT/'icon_vs_gfs_regime_comparisons.csv')
    d=d[d.year.astype(str).eq('2024-2025')]
    rows=[]
    for (zone,family,model),g in d.groupby(['zone','family','weather_model']):
        total=g[g.regime.eq('all')].iloc[0]
        parts=g[g.regime.isin(BIN_LABELS)]
        assert int(parts.n.sum())==int(total.n)
        for part in parts.itertuples():
            contribution=part.mae_delta_mw*part.n/total.n
            rows.append(dict(zone=zone,family=family,weather_model=model,wind_bin=part.regime,
                n=part.n,total_n=total.n,fraction_of_rows=part.n/total.n,
                mae_delta_contribution_mw=contribution,
                mae_change_contribution_pct_gfs_all=100*contribution/total.gfs_mae_mw,
                band='below15' if part.regime in BIN_LABELS[:3] else '15plus'))
        assert np.isclose(np.sum(parts.mae_delta_mw*parts.n/total.n),total.mae_delta_mw)
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'mae_change_contributions_by_speed_bin.csv',index=False)
    by_case=frame.groupby(['zone','family','weather_model','band']).mae_change_contribution_pct_gfs_all.sum().reset_index()
    by_case.groupby(['weather_model','band']).mae_change_contribution_pct_gfs_all.mean().reset_index().to_csv(OUT/'mae_contribution_summary_equal_case_weights.csv',index=False)


def main():
    OUT.mkdir(exist_ok=True)
    win_summary,overall=inventory_analysis()
    weather_stats,point_stats,power_stats,paired_stats,associations,curves,audit=[],[],[],[],[],[],[]
    for zone in ZONES:
        era,models,cols,w,p90=weather_frames(zone)
        points=','.join(c.split('_p')[-1] for c in cols)
        target=pd.read_parquet(BASE/'prepared'/f'{zone}_target.parquet')
        peak=float(target.loc[target.index.year.isin([2024,2025]),'actual_mw'].max())
        audit.append(dict(zone=zone,points=points,p90_2023=p90,observed_test_peak_mw=peak,
                          weather_hours=len(w),weather_high15_hours=int(w.era5_speed.ge(15).sum()),
                          weather_high20_hours=int(w.era5_speed.ge(20).sum())))
        # Same dates and same common ERA5 points for all three weather models.
        for regime,mask in regimes(w,p90):
            g=w.loc[mask]
            if g.empty:continue
            for model in MODELS:
                row=dict(zone=zone,weather_model=model,regime=regime,points=points,**score(g.era5_speed,g[f'speed_{model}']))
                if regime=='all':
                    slope,intercept=np.polyfit(g.era5_speed,g[f'speed_{model}'],1)
                    rev,rev_intercept=np.polyfit(g[f'speed_{model}'],g.era5_speed,1)
                    row.update(model_on_era5_slope=slope,model_on_era5_intercept=intercept,
                               era5_on_model_slope=rev,era5_on_model_intercept=rev_intercept)
                weather_stats.append(row)
        for col in cols:
            valid=era.index.isin(pd.DatetimeIndex(w.timestamp))
            a=era.loc[valid,col]
            for model in MODELS:
                b=models[model].loc[valid,col]
                for regime,mask in [('all',np.ones(len(a),bool)),('high_15plus',a>=15),('extreme_20plus',a>=20)]:
                    point_stats.append(dict(zone=zone,point=col.split('_p')[-1],weather_model=model,regime=regime,
                                            **score(a[mask],b[mask])))
        for family in FAMILIES:
            base=load_forecasts(zone,family,GFS).rename(columns={'forecast_mw':f'power_{GFS}'})
            d=base
            for model in MODELS[1:]:
                other=load_forecasts(zone,family,model)
                other=other.rename(columns={'forecast_mw':f'power_{model}','actual_mw':f'actual_{model}',
                                            'tso_forecast_mw':f'tso_{model}'})
                d=d.merge(other,on=KEYS,how='inner',validate='one_to_one')
                if not np.allclose(d.actual_mw,d[f'actual_{model}'],equal_nan=True,atol=1e-6):
                    raise ValueError('Actual values differ across matched weather runs')
                if not np.allclose(d.tso_forecast_mw,d[f'tso_{model}'],equal_nan=True,atol=1e-6):
                    raise ValueError('TSO values differ across matched weather runs')
            d=d.merge(w,on='timestamp',how='inner',validate='many_to_one')
            valid=d[['actual_mw','tso_forecast_mw']+[f'power_{m}' for m in MODELS]].notna().all(axis=1)
            d=d.loc[valid].copy()
            if not len(d):continue
            assert np.isfinite(d[[f'power_{m}' for m in MODELS]+['actual_mw']].to_numpy()).all()
            cutoff_keys=sorted(d.cutoff_utc.unique())
            for model in MODELS:
                d[f'we_{model}']=d[f'speed_{model}']-d.era5_speed
                d[f'pe_{model}']=d[f'power_{model}']-d.actual_mw
            # Long joined data allow row-level reproducibility of all regimes.
            d['zone']=zone;d['family']=family
            d.to_parquet(OUT/f'matched_hours__{zone}__{family}.parquet',index=False)
            for year,group in [('2024-2025',d)]+[(str(y),g) for y,g in d.groupby(d.timestamp.dt.year)]:
                for regime,mask in regimes(group,p90):
                    g=group.loc[mask]
                    if not len(g):continue
                    for model in MODELS:
                        weather_error=g[f'we_{model}'];power_error=g[f'pe_{model}']
                        record=dict(zone=zone,family=family,weather_model=model,year=year,regime=regime,
                            points=points,n=len(g),unique_hours=g.timestamp.nunique(),cutoffs=g.cutoff_utc.nunique(),
                            observed_test_peak_mw=peak,p90_2023=p90,actual_mean_mw=g.actual_mw.mean(),
                            weather_bias=weather_error.mean(),weather_mae=weather_error.abs().mean(),
                            power_bias_mw=power_error.mean(),power_mae_mw=power_error.abs().mean(),
                            power_rmse_mw=np.sqrt(np.mean(power_error**2)),
                            power_bias_pct_observed_peak=100*power_error.mean()/peak,
                            tso_bias_mw=(g.tso_forecast_mw-g.actual_mw).mean(),
                            tso_mae_mw=(g.tso_forecast_mw-g.actual_mw).abs().mean(),
                            weather_under_fraction=(weather_error<0).mean(),power_under_fraction=(power_error<0).mean(),
                            both_under_fraction=((weather_error<0)&(power_error<0)).mean(),
                            error_sign_agreement=((weather_error*power_error)>0).mean(),
                            signed_error_r=correlation(weather_error,power_error))
                        if year=='2024-2025' and regime in ['high_15plus','p90_2023','extreme_20plus']:
                            ci=bootstrap_means(g,{'weather_bias':weather_error,'power_bias_mw':power_error},cutoff_keys)
                            for name,(lo,hi) in ci.items():record[name+'_ci025']=lo;record[name+'_ci975']=hi
                        power_stats.append(record)
                    for model in MODELS[1:]:
                        a=g[f'pe_{model}'];b=g[f'pe_{GFS}']
                        delta_mae=a.abs()-b.abs();delta_bias=a-b
                        delta_w=g[f'speed_{model}']-g[f'speed_{GFS}']
                        delta_weather_abs=g[f'we_{model}'].abs()-g[f'we_{GFS}'].abs()
                        record=dict(zone=zone,family=family,weather_model=model,year=year,regime=regime,
                            n=len(g),unique_hours=g.timestamp.nunique(),cutoffs=g.cutoff_utc.nunique(),
                            gfs_mae_mw=b.abs().mean(),candidate_mae_mw=a.abs().mean(),
                            mae_change_pct=100*(a.abs().mean()/b.abs().mean()-1) if b.abs().mean()>0 else np.nan,
                            mae_delta_mw=delta_mae.mean(),bias_delta_mw=delta_bias.mean(),
                            weather_abs_error_delta=delta_weather_abs.mean(),
                            weather_delta_power_delta_r=correlation(delta_w,delta_bias),
                            absolute_error_change_r=correlation(delta_weather_abs,delta_mae))
                        if year=='2024-2025' and regime in ['high_15plus','p90_2023','extreme_20plus']:
                            ci=bootstrap_means(g,{'mae_delta_mw':delta_mae,'bias_delta_mw':delta_bias},cutoff_keys)
                            for name,(lo,hi) in ci.items():record[name+'_ci025']=lo;record[name+'_ci975']=hi
                        paired_stats.append(record)
            for bin_name in BIN_LABELS:
                bins=pd.cut(d.era5_speed,EDGES,right=False,labels=BIN_LABELS)
                g=d.loc[bins.eq(bin_name)]
                if not len(g):continue
                curves.append(dict(zone=zone,family=family,wind_bin=bin_name,n=len(g),
                    actual_pct_peak=100*g.actual_mw.mean()/peak,tso_pct_peak=100*g.tso_forecast_mw.mean()/peak,
                    **{f'{m}_pct_peak':100*g[f'power_{m}'].mean()/peak for m in MODELS}))
            print(f'Analyzed {zone} {family}: {len(d)} matched rows, {int(d.era5_speed.ge(15).sum())} high-wind rows',flush=True)
    outputs=[('weather_calibration_and_regimes.csv',weather_stats),('weather_point_high_wind_errors.csv',point_stats),
             ('power_weather_regime_metrics.csv',power_stats),('icon_vs_gfs_regime_comparisons.csv',paired_stats),
             ('empirical_power_curves.csv',curves),('regime_definition_and_coverage.csv',audit)]
    for filename,rows in outputs:pd.DataFrame(rows).to_csv(OUT/filename,index=False)
    config=dict(analysis='post-hoc error alignment; no new forecast inference',zones=ZONES,years=[2024,2025],
        error_sign='forecast minus ERA5 (weather) or observed generation (power)',
        reference='ERA5 reanalysis proxy, not independent turbine or mast observations',
        wind_speed_units='as supplied, provisionally m/s; API units still unverified',
        high_wind_definition='ERA5 common-point arithmetic mean >=15; >=20 and 2023 P90 sensitivities',
        conditioning='ERA5 rather than GFS avoids selecting events using the error-prone forecast',
        common_points='intersection of ERA5/GFS/ICON-EU/ICON Global; FR and NL use 1–3, other zones 1–4',
        power_matching='exact origin/delivery/horizon intersection for all three weather runs within each family/zone',
        inference='7-calendar-day circular moving-block bootstrap, 1000 replicates, hourly sums/counts; no intervals if fewer than 10 cutoff groups',
        normalization='observed 2024–2025 generation peak, not installed capacity',
        limitations=['observational association, not causal identification','TSO covariates and model adaptation confound propagation',
            'model grids differ; means are unweighted proxies, not fleet-weighted winds','wind-to-power relation is nonlinear',
            'dates and coverage vary between forecast families','multiple comparisons are exploratory; no multiplicity correction'])
    (OUT/'analysis_config.json').write_text(json.dumps(config,indent=2))
    all_model_weather_analysis()
    grid_level_alignment()
    decompose_mae_changes()
    plot_results()
    write_report()


def plot_results():
    os.environ.setdefault('MPLCONFIGDIR',str(BASE/'matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={GFS:'#cf6235','icon_eu':'#168558','icon_global':'#426bb6'}
    weather=pd.read_csv(OUT/'weather_calibration_and_regimes.csv')
    metrics=pd.read_csv(OUT/'power_weather_regime_metrics.csv')
    pairs=pd.read_csv(OUT/'icon_vs_gfs_regime_comparisons.csv')
    fig,axes=plt.subplots(2,4,figsize=(15,8),sharex=True)
    for zone,ax in zip(ZONES,axes.flat):
        for model in MODELS:
            g=weather[(weather.zone==zone)&(weather.weather_model==model)].set_index('regime').reindex(BIN_LABELS)
            values=g.bias.where(g.n>=30)
            ax.plot(range(6),values,'o-',color=colors[model],label=LABELS[model])
        ax.axhline(0,color='black',lw=.8);ax.set_title(zone);ax.set_xticks(range(6),BIN_LABELS,rotation=25)
        ax.set_ylabel('Weather bias (forecast − ERA5)');ax.set_xlabel('ERA5 mean 100 m speed bin (provisional m/s)')
        ax.axvspan(2.5,5.5,color='gray',alpha=.08)
    axes.flat[-1].axis('off');handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower right',bbox_to_anchor=(.96,.12));fig.suptitle('Wind-speed bias by reference-wind regime, 2024–2025\nSame hours and common reference points; bins with fewer than 30 hours are omitted')
    fig.tight_layout(rect=(0,0,1,.93));fig.savefig(OUT/'weather_bias_by_speed.png',dpi=170);plt.close(fig)
    high=metrics[(metrics.year.astype(str)=='2024-2025')&(metrics.regime=='high_15plus')&(metrics.weather_model==GFS)]
    fig,axes=plt.subplots(1,2,figsize=(15,6))
    for ax,column,title,unit in [(axes[0],'weather_bias','GFS weather bias','Provisional m/s'),
                                (axes[1],'power_bias_pct_observed_peak','GFS offshore-generation bias','% of observed generation peak')]:
        matrix=high.pivot(index='zone',columns='family',values=column).reindex(index=ZONES,columns=FAMILIES)
        data=matrix.to_numpy();limit=max(float(np.nanmax(np.abs(data))),.01)
        im=ax.imshow(data,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
        ax.set_xticks(range(len(FAMILIES)),FAMILIES,rotation=40,ha='right');ax.set_yticks(range(len(ZONES)),ZONES)
        for (i,j),v in np.ndenumerate(data):
            if np.isfinite(v):ax.text(j,i,f'{v:+.2f}',ha='center',va='center',fontsize=9,color='white' if abs(v)>.65*limit else 'black')
        ax.set_title(title);fig.colorbar(im,ax=ax,label=unit)
    fig.suptitle('High reference wind (ERA5 common-point mean ≥15): does the error sign align?\nExact matched power-forecast hours; positive = overprediction, negative = underprediction')
    fig.tight_layout(rect=(0,0,1,.9));fig.savefig(OUT/'high_wind_weather_power_bias.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(15,6))
    for ax,model in zip(axes,['icon_eu','icon_global']):
        g=pairs[(pairs.year.astype(str)=='2024-2025')&(pairs.regime=='high_15plus')&(pairs.weather_model==model)]
        matrix=g.pivot(index='zone',columns='family',values='mae_change_pct').reindex(index=ZONES,columns=FAMILIES)
        count=g.pivot(index='zone',columns='family',values='n').reindex(index=ZONES,columns=FAMILIES)
        matrix=matrix.where(count>=30);data=matrix.to_numpy();limit=max(5,float(np.nanmax(abs(data))))
        im=ax.imshow(data,cmap='RdYlGn_r',vmin=-limit,vmax=limit,aspect='auto')
        ax.set_xticks(range(len(FAMILIES)),FAMILIES,rotation=40,ha='right');ax.set_yticks(range(len(ZONES)),ZONES)
        for (i,j),v in np.ndenumerate(data):
            if np.isfinite(v):ax.text(j,i,f'{v:+.1f}%',ha='center',va='center',fontsize=9,color='white' if abs(v)>.7*limit else 'black')
        ax.set_title(LABELS[model]+' vs GFS');fig.colorbar(im,ax=ax,label='Power MAE change (%)')
    fig.suptitle('High-wind power forecast accuracy on identical hours and points\nERA5 mean ≥15; negative favors ICON; cells with fewer than 30 forecast rows omitted')
    fig.tight_layout(rect=(0,0,1,.9));fig.savefig(OUT/'high_wind_icon_mae_change.png',dpi=170);plt.close(fig)
    curves=pd.read_csv(OUT/'empirical_power_curves.csv')
    fig,axes=plt.subplots(2,4,figsize=(15,8),sharex=True)
    for zone,ax in zip(ZONES,axes.flat):
        g=curves[(curves.zone==zone)&(curves.family=='timesfm3')].set_index('wind_bin').reindex(BIN_LABELS)
        ax.plot(range(6),g.actual_pct_peak.where(g.n>=30),'o-',color='black',lw=2,label='Actual')
        for model in MODELS:ax.plot(range(6),g[f'{model}_pct_peak'].where(g.n>=30),'o--',color=colors[model],label=LABELS[model])
        ax.set_title(zone);ax.set_xticks(range(6),BIN_LABELS,rotation=25);ax.set_xlabel('ERA5 mean speed bin (provisional m/s)');ax.set_ylabel('% of observed generation peak');ax.axvspan(2.5,5.5,color='gray',alpha=.08)
    axes.flat[-1].axis('off');handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower right',bbox_to_anchor=(.96,.1))
    fig.suptitle('Empirical generation versus reference wind: TimesFM3 matched forecast windows\nThese are aggregate conditional means, not turbine power curves; bins with n<30 omitted')
    fig.tight_layout(rect=(0,0,1,.93));fig.savefig(OUT/'empirical_generation_vs_speed_timesfm3.png',dpi=170);plt.close(fig)


def write_report():
    weather=pd.read_csv(OUT/'weather_calibration_and_regimes.csv')
    power=pd.read_csv(OUT/'power_weather_regime_metrics.csv')
    pairs=pd.read_csv(OUT/'icon_vs_gfs_regime_comparisons.csv')
    wins=pd.read_csv(OUT/'weather_model_power_win_counts.csv')
    rows=['# High-wind weather and offshore-generation error alignment','',
        'Post-hoc analysis of saved 2024–2025 forecasts for BE, DE, FR, NL, DK1, DK2 and PT. No models were retrained or rerun. Positive error means forecast minus reference/actual.','',
        '## What the colleague’s figures establish','',
        'The figures label Pearson correlation r, not forecast R². Squared correlation is not the same as 1−SSE/SST for the uncalibrated forecast. A high r can coexist with an offset or scale bias. ICON-EU is not explicitly labelled in those panels, and ECMWF IFS is not in our experiment, so the inventories do not match exactly. The user confirmed 2024–2025, excluding PT and ES; a panel-by-panel zone/pooling mapping was not supplied.','',
        'The bottom-row ERA5-versus-GFS panel has GFS on the horizontal axis and ERA5 on the vertical axis. A slope below one there does not by itself prove GFS underprediction; intercepts and conditional means matter. Directly calculate GFS−ERA5 at high reference wind instead of reading the sign from the reverse regression.','',
        '## Overall power forecast claim','',
        '| Weather model | MAE wins versus GFS | Comparisons | Median MAE change |','|---|---:|---:|---:|']
    for model in ['icon_eu','icon_global']:
        r=wins[wins.weather_model.eq(model)].iloc[0];rows.append(f'| {LABELS[model]} | {int(r.wins)} | {int(r.comparisons)} | {r.median_mae_change_pct:+.2f}% |')
    rows+=['','ICON models are often strong, but “outperform GFS in every bidding zone” is not true for every forecast family. See the complete 6×7 exception matrices. Regional model comparisons have their own date/point support, so do not rank their pooled median changes as a single common-support leaderboard.','',
           '## Direct weather check at ERA5 mean speed ≥15','',
           'The speed unit is provisionally m/s, as in the main experiment. Regimes use the mean of shared ERA5 points, rather than forecast wind, to avoid selecting high-wind events using the forecast error itself.','',
           '| Zone | High-wind hours | GFS speed bias | ICON-EU speed bias | ICON Global speed bias |','|---|---:|---:|---:|---:|']
    high=weather[weather.regime.eq('high_15plus')]
    for zone in ZONES:
        g=high[high.zone.eq(zone)].set_index('weather_model')
        rows.append(f'| {zone} | {int(g.loc[GFS,"n"])} | {g.loc[GFS,"bias"]:+.3f} | {g.loc["icon_eu","bias"]:+.3f} | {g.loc["icon_global","bias"]:+.3f} |')
    point=pd.read_csv(OUT/'weather_point_high_wind_errors.csv')
    point=point[point.weather_model.eq(GFS)&point.regime.eq('high_15plus')&point.bias.lt(0)]
    rows+=['','The regional mean hides local underestimation. The point-level weather check finds negative high-wind GFS bias in the following cases (point-specific ERA5 ≥15):','',
           '| Zone | Point | High-wind point-hours | GFS speed bias |','|---|---:|---:|---:|']
    for r in point.itertuples():rows.append(f'| {r.zone} | {int(r.point)} | {int(r.n)} | {r.bias:+.3f} |')
    rows+=['','grid_specific_high_wind_power_alignment.csv checks generation on those individual-point event hours for every family. original_six_zone_grid_calibration.csv also pools the original six zones per grid, excluding PT/ES, for a closer comparison with the colleague’s scope; point 4 omits FR/NL because of their ERA5 exclusions.']
    original=pd.read_csv(OUT/'original_six_zone_grid_calibration.csv')
    original=original[original.weather_model.eq(GFS)]
    rows+=['','For the original six zones pooled by grid (excluding PT/ES), the reverse-regression slopes below one coexist with positive high-wind GFS bias:','',
           '| Grid | All-hour r | All-hour forecast R² | ERA5-on-GFS slope | GFS bias when point ERA5 ≥15 |',
           '|---|---:|---:|---:|---:|']
    for point in sorted(original.point.unique()):
        g=original[original.point.eq(point)].set_index('regime')
        allrow=g.loc['all'];highrow=g.loc['high_15plus']
        rows.append(f'| {int(point)} | {allrow.r:.3f} | {allrow.r2:.3f} | {allrow.era5_on_model_slope:.3f} | {highrow.bias:+.3f} |')
    rows+=['','These weather-only rows use all shared weather hours. The next table restricts weather to actual matched power forecast windows, so its weather bias can differ. ERA5 is a reanalysis proxy; grid-cell mismatch is part of the error.','',
           '## Does high-wind GFS power error have the same sign?','',
           'The following is a readable TimesFM3 slice. The CSV contains every family, annual results, fixed speed bins, ≥20, 2023 P90, any-grid high wind, and forecast-selected high wind sensitivities.','',
           '| Zone | Matched high-wind rows | GFS speed bias | GFS power bias (MW) | GFS power MAE (MW) | ICON-EU MAE change | ICON Global MAE change |',
           '|---|---:|---:|---:|---:|---:|---:|']
    highpower=power[power.year.astype(str).eq('2024-2025')&power.regime.eq('high_15plus')]
    highpairs=pairs[pairs.year.astype(str).eq('2024-2025')&pairs.regime.eq('high_15plus')]
    for zone in ZONES:
        g=highpower[highpower.zone.eq(zone)&highpower.family.eq('timesfm3')&highpower.weather_model.eq(GFS)].iloc[0]
        q=highpairs[highpairs.zone.eq(zone)&highpairs.family.eq('timesfm3')].set_index('weather_model')
        rows.append(f'| {zone} | {int(g.n)} | {g.weather_bias:+.3f} | {g.power_bias_mw:+.2f} | {g.power_mae_mw:.2f} | {q.loc["icon_eu","mae_change_pct"]:+.1f}% | {q.loc["icon_global","mae_change_pct"]:+.1f}% |')
    gfs_high=highpower[highpower.weather_model.eq(GFS)]
    same=int((gfs_high.weather_bias*gfs_high.power_bias_mw>0).sum())
    rows+=['',f'Across all 42 zone/family cases, {int(gfs_high.weather_bias.lt(0).sum())} have negative mean weather bias and {int(gfs_high.power_bias_mw.lt(0).sum())} have negative mean power bias; mean-error signs match in {same}/42. That is not evidence of universal high-wind underprediction propagation. In PT, mean weather bias is negative but mean generation bias is positive for every family.',
        '', 'For ≥15 wind, ICON-EU improves power MAE in '+str(int(highpairs[highpairs.weather_model.eq('icon_eu')].mae_change_pct.lt(0).sum()))+'/42 comparisons; ICON Global improves it in '+str(int(highpairs[highpairs.weather_model.eq('icon_global')].mae_change_pct.lt(0).sum()))+'/42. Their overall advantages do not imply an advantage in this high-wind regime.',
        '', 'At this threshold, the TimesFM3 point estimates are positive in all seven zones, but the 7-day bootstrap intervals include zero for BE and FR. Extreme-wind PT samples are sparse. Inspect the intervals, annual splits and alternative regimes before generalizing.',
        '', 'The additive MAE decomposition in mae_change_contributions_by_speed_bin.csv shows which wind bins contribute to the overall gain. Contributions are weighted by matched-hour frequency within each case; the summary averages normalized contributions equally across the 42 zone/family cases, not by generation volume.',
        '', '## Are French and HARMONIE models uniformly worst?', '',
        '| Model | Power MAE wins vs matched GFS | Comparisons | Median change |', '|---|---:|---:|---:|']
    for model in ['arome_france','meteofrance_arome_france_hd','meteofrance_arpege_europe','dmi_harmonie_arome_europe','knmi_harmonie_arome_netherlands','icon_d2']:
        r=wins[wins.weather_model.eq(model)].iloc[0]
        rows.append(f'| {model} | {int(r.wins)} | {int(r.comparisons)} | {r.median_mae_change_pct:+.2f}% |')
    rows+=['','These are individual candidate-versus-GFS comparisons with different point/date support; the medians are descriptive. AROME/ARPEGE and DMI cannot be grouped together as uniformly worst. The [Météo-France documentation](https://open-meteo.com/en/docs/meteofrance-api) distinguishes ARPEGE/AROME coverage, and the [DMI documentation](https://open-meteo.com/en/docs/dmi-api) describes a Central/Northern European domain. Regional coverage is a plausible factor, not a demonstrated explanation for an error ranking.',
        '', 'For an apples-to-apples weather-only rank, weather_all_models_common_support_rankings.csv restricts each zone to points and dates shared by all available candidates. This narrows FR to point 1, DK1 to points 1/3 and PT to points 3/4; it is not a full-zone rank. weather_all_models_matched_calibration.csv retains broader pairwise native coverage and includes r, prediction R² and high-wind scores.']
    contributions=pd.read_csv(OUT/'mae_contribution_summary_equal_case_weights.csv')
    rows+=['','## Where do the overall ICON gains come from?','',
           '| Weather model | Contribution below 15 | Contribution at ≥15 | Total mean MAE change |',
           '|---|---:|---:|---:|']
    for model in ['icon_eu','icon_global']:
        g=contributions[contributions.weather_model.eq(model)].set_index('band').mae_change_contribution_pct_gfs_all
        rows.append(f'| {LABELS[model]} | {g.loc["below15"]:+.3f} pp | {g.loc["15plus"]:+.3f} pp | {g.sum():+.3f}% |')
    rows+=['','Each case is normalized by its own all-hour GFS MAE, then the 42 case contributions receive equal weights. This is a mean decomposition, whereas the earlier headline uses medians. Below-15 conditions account for essentially all the average benefit; the ≥15 contribution is approximately neutral. This identifies the regime of the benefit, not its causal origin.']
    rows+=['','## Interpretation and limits','',
        '- Test the underprediction hypothesis using signed bias and joint sign frequencies, not just MAE or correlation. If GFS weather bias is positive but generation bias is negative on the same hours, simple same-sign propagation is not supported.',
        '- Even same-sign errors are observational alignment, not proof of upstream causation. Each saved model was fitted/conditioned on its own weather history and TSO inputs; this is not a fixed-model intervention swapping only future weather.',
        '- Wind-to-power sensitivity changes with operating region. The [NREL reference turbine report](https://www.nrel.gov/docs/fy09osti/38060.pdf) illustrates distinct cut-in, rated and cut-out regimes. Those example turbine thresholds are not assumed to apply to these fleets; empirical aggregate curves are supplied instead.',
        '- FR and NL use common ERA5 points 1–3 for regime definition because point 4 was excluded. GFS/ICON power forecasts still use their original four-point inputs. Other zones use points 1–4. These are unweighted grid means, not fleet-weighted rotor winds.',
        '- Generation is normalized by observed 2024–2025 peak for cross-zone figures, not installed capacity. Fleet growth, outages, curtailment and TSO information can affect aggregate relationships.',
        '- Seven-calendar-day moving-block bootstrap intervals use hourly sums/counts and keep zero-event days. No intervals are reported for fewer than ten distinct cutoff groups. Sparse extreme-wind samples and multiple exploratory comparisons need care.',
        '- Temporal forecast vintages and API units remain unverified; foundation pretraining overlap is not excluded. This remains a retrospective, exploratory analysis.','',
        '## Files','',
        '- weather_calibration_and_regimes.csv: bias/MAE/RMSE/r/forecast-R² and both regression orientations on common points/hours.',
        '- weather_point_high_wind_errors.csv: direct check for each grid point, including sparse extreme samples.',
        '- grid_specific_high_wind_power_alignment.csv: power/weather sign alignment when each individual reference point exceeds 15 or 20.',
        '- original_six_zone_grid_calibration.csv: pooled original-six-zone r, forecast R², bias and reverse regression per grid, without PT/ES.',
        '- weather_all_models_matched_calibration.csv: all candidates against ERA5/GFS on their matched native coverage; r and forecast R² are separate.',
        '- weather_all_models_common_support_rankings.csv: all available candidates ranked on exactly shared weather points/hours, with restricted coverage explicit.',
        '- power_weather_regime_metrics.csv: all families, signed weather/power error, matched TSO error, sign agreement and bootstrap intervals.',
        '- icon_vs_gfs_regime_comparisons.csv: paired MAE/bias changes, bootstrap intervals, and hour-by-hour weather-change/power-change associations.',
        '- mae_change_contributions_by_speed_bin.csv: exact additive decomposition of total matched MAE change into reference-wind bins.',
        '- matched_hours__ZONE__FAMILY.parquet: row-level matched inputs/errors for reproduction.',
        '- regime_definition_and_coverage.csv and analysis_config.json: thresholds, reference points, sample coverage and assumptions.','',
        '![Weather bias by speed](weather_bias_by_speed.png)','',
        '![High wind signed weather/power errors](high_wind_weather_power_bias.png)','',
        '![High wind ICON power MAE changes](high_wind_icon_mae_change.png)','',
        '![Empirical aggregate generation curves](empirical_generation_vs_speed_timesfm3.png)']
    (OUT/'REPORT.md').write_text('\n'.join(rows)+'\n')
    print('Saved',OUT/'REPORT.md',flush=True)


if __name__=='__main__':main()
