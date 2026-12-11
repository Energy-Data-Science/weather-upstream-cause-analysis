"""Compare percentage error reductions on identical weather/power evaluation rows."""
from plot_weather_power_improvements import BASE, FIGURE_ZONES, WEATHER_LABELS
from plot_direction_power_comparisons import angular_error, KEYS
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DEST=BASE/'weather_power_reduction_audit'

def main():
    DEST.mkdir(exist_ok=True)
    scores=pd.read_csv(BASE/'downstream_matched_vs_gfs.csv',dtype={'year':str})
    cases=scores[scores.family.isin(['timesfm3','timestral'])&scores.year.eq('2024-2025')&scores.role.eq('forecast_candidate')&scores.both_series_complete&scores.zone.isin(FIGURE_ZONES)&~scores.weather_model.eq('ncep_gfs_global')]
    cache={};hourly=[];audit=[]
    def forecast(z,f,m):
        k=(z,f,m)
        if k not in cache:
            paths=sorted((BASE/'forecasts'/f'{f}__{z}__{m}').glob('*.parquet'))
            d=pq.read_table([str(p) for p in paths],columns=KEYS+['actual_mw','forecast_mw']).to_pandas()
            assert not d.duplicated(KEYS).any()
            d=d[d.timestamp.dt.year.isin([2024,2025])]
            if m.startswith('ncep_gfs_global'):cache[k]=d
            return d
        return cache[k]
    for case in cases.itertuples():
        weather=[pd.read_parquet(BASE/'prepared'/f'{case.zone}__{m}.parquet') for m in ['era5',case.weather_model,case.gfs_control]]
        pts=[p for p in str(case.points).split(',') if all(f'{f}_p{p}' in w for w in weather for f in ['speed','sin','cos'])]
        arr=[];valid=weather[0].index.year.isin([2024,2025])
        for w in weather:
            a={f:w[[f'{f}_p{p}' for p in pts]].to_numpy(float) for f in ['speed','sin','cos']}
            for v in a.values():valid &= np.isfinite(v).all(axis=1)
            valid &= (np.hypot(a['sin'],a['cos'])>1e-8).all(axis=1)
            a['angle']=np.rad2deg(np.arctan2(a['sin'],a['cos']))%360
            arr.append(a)
        era,candidate,gfs=arr
        si=np.sin(np.deg2rad(era['angle'])).mean(axis=1);co=np.cos(np.deg2rad(era['angle'])).mean(axis=1)
        w=pd.DataFrame(dict(ref_speed=era['speed'].mean(axis=1),ref_direction=np.rad2deg(np.arctan2(si,co))%360,
            resultant=np.hypot(si,co),speed_candidate=np.abs(candidate['speed']-era['speed']).mean(axis=1),
            speed_gfs=np.abs(gfs['speed']-era['speed']).mean(axis=1),
            direction_candidate=angular_error(candidate['angle'],era['angle']).mean(axis=1),
            direction_gfs=angular_error(gfs['angle'],era['angle']).mean(axis=1)),index=weather[0].index)
        w.loc[~valid,:]=np.nan
        a=forecast(case.zone,case.family,case.weather_model)
        b=forecast(case.zone,case.family,case.gfs_control)
        d=a.merge(b,on=KEYS,validate='one_to_one',suffixes=('','_gfs'))
        assert np.allclose(d.actual_mw,d.actual_mw_gfs,equal_nan=True)
        d=d.dropna(subset=['actual_mw','forecast_mw','forecast_mw_gfs'])
        n_before=len(d)
        d=d.join(w,on='timestamp').dropna(subset=list(w.columns)).copy()
        d['power_candidate']=(d.forecast_mw-d.actual_mw).abs()
        d['power_gfs']=(d.forecast_mw_gfs-d.actual_mw).abs()
        d['zone']=case.zone;d['family']=case.family;d['weather_model']=case.weather_model
        hourly.append(d[['cutoff_utc','zone','family','weather_model','ref_speed','ref_direction','resultant']+[f'{k}_{m}' for k in ['power','speed','direction'] for m in ['candidate','gfs']]])
        audit.append(dict(zone=case.zone,family=case.family,weather_model=case.weather_model,points=','.join(pts),n_before=n_before,n_matched=len(d)))
    d=pd.concat(hourly,ignore_index=True)
    d.to_parquet(DEST/'matched_error_samples.parquet',index=False)
    pd.DataFrame(audit).to_csv(DEST/'support_audit.csv',index=False)
    def summarize(g,ident):
        row=dict(ident,n=len(g),origins=g.cutoff_utc.nunique(),zones=g.zone.nunique())
        for k in ['power','speed','direction']:
            a,b=g[f'{k}_candidate'].mean(),g[f'{k}_gfs'].mean()
            row[f'{k}_candidate_mae']=a;row[f'{k}_gfs_mae']=b
            row[f'{k}_change_pct']=100*(a/b-1)
        return row
    zone=[];pooled=[];bins=[]
    for (f,m,z),g in d.groupby(['family','weather_model','zone']):
        zone.append(summarize(g,dict(family=f,weather_model=m,zone=z)))
    for (f,m),g in d.groupby(['family','weather_model']):
        pooled.append(summarize(g,dict(family=f,weather_model=m)))
        for metric in ['speed','direction']:
            x=g.copy()
            if metric=='speed':x['bin']=np.floor(x.ref_speed).astype(int)
            else:
                x=x[x.resultant.ge(.1)].copy();x['bin']=(np.floor((x.ref_direction+15)/30).astype(int)%12)*30
            for band,t in x.groupby('bin'):
                if len(t)<100 or t.cutoff_utc.nunique()<10:continue
                bins.append(summarize(t,dict(family=f,weather_model=m,bin_metric=metric,bin=band)))
    zone=pd.DataFrame(zone);pooled=pd.DataFrame(pooled);bins=pd.DataFrame(bins)
    for frame,name in [(zone,'by_zone'),(pooled,'pooled'),(bins,'by_regime')]:
        for metric in ['speed','direction']:
            frame[f'{metric}_both_improve']=(frame[f'{metric}_change_pct']<0)&(frame.power_change_pct<0)
            frame[f'{metric}_power_reduction_smaller']=frame[f'{metric}_both_improve']&(frame.power_change_pct>frame[f'{metric}_change_pct'])
        frame.to_csv(DEST/f'{name}.csv',index=False)
    print('POOLED (% change, negative = lower MAE):')
    print(pooled[['family','weather_model','n','power_change_pct','speed_change_pct','direction_change_pct']].round(3).to_string(index=False))
    for metric in ['speed','direction']:
        subset=zone[zone[f'{metric}_both_improve']]
        print(metric,'ZONE: power reduction smaller in',int(subset[f'{metric}_power_reduction_smaller'].sum()),'of',len(subset),'jointly improving model-family-zone comparisons')
        subset=bins[bins.bin_metric.eq(metric)&bins[f'{metric}_both_improve']]
        print(metric,'BIN: power reduction smaller in',int(subset[f'{metric}_power_reduction_smaller'].sum()),'of',len(subset),'jointly improving model-family bins')
    print(DEST)
if __name__=='__main__':main()
