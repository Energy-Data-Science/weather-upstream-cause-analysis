"""Coverage-aware retrospective offshore wind comparison, 2024–2025.

Run prepare, then run --family ..., then report. All outputs stay in this project.
The input archive has no forecast vintages: results are NOT an as-of backtest.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('WEATHER_STUDY_OUTPUT', ROOT / 'outputs/weather_model_comparison_2024_2025'))
WEATHER = ROOT / 'data/raw_weather'
DASH = ROOT / 'vendor'
RAW = ROOT / 'data/entsoe_raw'
ZONES = ['BE', 'DE', 'FR', 'DK1', 'DK2', 'PT']
FAMILIES = ['ridge', 'xgboost', 'chronos2', 'timesfm3', 't0_gamma', 'timestral']
GFS = 'ncep_gfs_global'
INDEX = pd.date_range('2023-01-01', '2026-01-02', freq='h', tz='UTC', inclusive='left')


def save_json(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, default=str))
    temp.replace(path)


def entsoe(zone, variable):
    frozen = ROOT / 'data/targets' / f'{zone}_target.parquet'
    target = pd.read_parquet(frozen)
    column = 'actual_mw' if variable.startswith('actual') else 'tso_forecast_mw'
    return target[column].reindex(INDEX), [dict(zone=zone, variable=variable,
        source=f'data/targets/{zone}_target.parquet', policy='frozen cleaned hourly source')]


def normalize_height(d):
    """Retain supplied 100m; fill only missing values without double conversion."""
    d = d.copy()
    s, direction = d.wind_speed_100m.copy(), d.wind_direction_100m.copy()
    method = pd.Series('supplied_100m', index=d.index)
    a, b = d.wind_speed_80m, d.wind_speed_120m
    both = s.isna() & a.gt(0) & b.gt(0)
    w = np.log(100/80) / np.log(120/80)
    s.loc[both] = np.exp((1-w)*np.log(a[both]) + w*np.log(b[both]))
    method.loc[both] = 'log_height_interpolation_80_120'
    for height in [80, 120]:
        use = s.isna() & d[f'wind_speed_{height}m'].ge(0)
        s.loc[use] = d.loc[use, f'wind_speed_{height}m'] * (100/height)**0.11
        method.loc[use] = f'power_law_{height}_alpha_0.11'
    # Circular interpolation avoids averaging 359 and 1 degrees to 180.
    da, db = d.wind_direction_80m, d.wind_direction_120m
    use = direction.isna() & da.notna() & db.notna()
    xx = (1-w)*np.cos(np.deg2rad(da)) + w*np.cos(np.deg2rad(db))
    yy = (1-w)*np.sin(np.deg2rad(da)) + w*np.sin(np.deg2rad(db))
    direction.loc[use] = np.rad2deg(np.arctan2(yy[use], xx[use])) % 360
    direction = direction.fillna(da).fillna(db)
    s = s.where(s.ge(0))
    d['speed'] = s
    d['sin'] = np.sin(np.deg2rad(direction))
    d['cos'] = np.cos(np.deg2rad(direction))
    d['height_method'] = method.where(s.notna(), 'unavailable')
    return d


def merge_zone_audit(filename, rows, selected_zones):
    """Replace audits only for explicitly prepared zones, preserving earlier inputs."""
    path = OUT/filename
    fresh = pd.DataFrame(rows)
    old = pd.read_csv(path) if path.exists() and path.stat().st_size>1 else pd.DataFrame()
    if 'zone' in old:
        old = old[~old.zone.isin(selected_zones)]
    pd.concat([old, fresh], ignore_index=True).to_csv(path, index=False)


def prepare(selected_zones=None):
    selected_zones = ZONES if selected_zones is None else selected_zones
    if not set(selected_zones).issubset(ZONES):
        raise ValueError(f'Unknown zones: {selected_zones}')
    for folder in ['prepared', 'forecasts', 'status', 'source_audit']:
        (OUT/folder).mkdir(parents=True, exist_ok=True)
    for name in ['historical_offshore_best_configs_and_scores.csv', 'historical_new_zone_best_cases.csv']:
        source = ROOT / 'config' / name
        pd.read_csv(source).to_csv(OUT / name, index=False)
    coverage, height_audit, upstream, target_audit, manifest, duplicates = [], [], [], [], [], []
    for zone in selected_zones:
        actual, audit = entsoe(zone, 'actual_offshore_wind_generation')
        target_audit.extend(audit)
        tso, audit = entsoe(zone, 'forecast_offshore_wind_generation')
        target_audit.extend(audit)
        target = pd.DataFrame({'actual_mw': actual, 'tso_forecast_mw': tso})
        dt = INDEX
        for name, values in [('hour', dt.hour), ('dayofweek',dt.dayofweek), ('month',dt.month), ('is_weekend', (dt.dayofweek>=5).astype(int))]:
            target[name] = values
        target.to_parquet(OUT/'prepared'/f'{zone}_target.parquet')
        path = WEATHER/f'{zone}_offshore.parquet.gzip'
        raw = pd.read_parquet(path)
        # A conflicting model/point time series cannot be averaged or arbitrarily chosen.
        dup = raw[raw.duplicated(['model','point','date'],keep=False)]
        for (model,point),group in dup.groupby(['model','point']):
            duplicates.append(dict(zone=zone,model=model,point=int(point),rows=len(group),
                action='exclude entire ambiguous model-point series',distinct_rows=len(group.drop_duplicates())))
            raw=raw[~(raw.model.eq(model)&raw.point.eq(point))]
        d = normalize_height(raw)
        exclusions = WEATHER/f'{zone}_offshore_missing_data.csv'
        missing = pd.read_csv(exclusions) if exclusions.exists() else pd.DataFrame(columns=['model','point'])
        models = {}
        for model, group in d.groupby('model'):
            excluded = set(missing.loc[missing.model.eq(model), 'point'].astype(int))
            points = sorted(set(group.point.astype(int)) - excluded)
            points = [p for p in points if group.loc[group.point.eq(p),'speed'].notna().any()]
            if not points:
                coverage.append(dict(zone=zone, weather_model=model, points='', status='outside_spatial_coverage'))
                continue
            group = group[group.point.isin(points)].copy()
            wide = group.pivot(index='date', columns='point', values=['speed','sin','cos'])
            wide.columns = [f'{feature}_p{int(point)}' for feature, point in wide.columns]
            wide = wide.reindex(INDEX).astype('float32')
            models[model] = wide
            for point, g in group.groupby('point'):
                test = g[g.date.dt.year.isin([2024,2025])]
                good = test[['speed','sin','cos']].notna().all(axis=1)
                coverage.append(dict(zone=zone,weather_model=model,point=point,status='covered',
                    valid_test_hours=int(good.sum()),expected_test_hours=17544,
                    first_valid=g.loc[g.speed.notna(),'date'].min(),last_valid=g.loc[g.speed.notna(),'date'].max(),
                    latitude=g.lat.median(),longitude=g.lon.median()))
                for h in [80,120]:
                    mask = test.wind_speed_100m.gt(0) & test[f'wind_speed_{h}m'].gt(0)
                    ratio = (test.loc[mask,'wind_speed_100m']/test.loc[mask,f'wind_speed_{h}m']).to_numpy()
                    median = float(np.median(ratio)) if len(ratio) else np.nan
                    height_audit.append(dict(zone=zone,weather_model=model,point=point,height=h,n=len(ratio),
                        ratio_median=median,ratio_p05=np.quantile(ratio,.05) if len(ratio) else np.nan,
                        ratio_p95=np.quantile(ratio,.95) if len(ratio) else np.nan,
                        fraction_near_constant_ratio=float(np.mean(np.isclose(ratio,median,rtol=2e-6))) if len(ratio) else np.nan,
                        effective_power_exponent=np.log(median)/np.log(100/h) if median>0 else np.nan))
            file = OUT/'prepared'/f'{zone}__{model}.parquet'
            wide.to_parquet(file)
            manifest.append(dict(zone=zone,weather_model=model,source_model=model,points=points,
                                 covariates=list(wide.columns),role='reanalysis_reference' if model=='era5' else 'forecast_candidate'))
        # GFS with the identical point subset separates weather changes from coverage changes.
        masks = {tuple(int(c.split('_p')[-1]) for c in w.columns if c.startswith('speed')) for w in models.values()}
        full_points = tuple(int(c.split('_p')[-1]) for c in models[GFS].columns if c.startswith('speed'))
        for points in sorted(masks):
            if points == full_points:
                continue
            name = GFS+'__points_'+'-'.join(map(str,points))
            wide = models[GFS][[f'{f}_p{p}' for f in ['speed','sin','cos'] for p in points]]
            wide.to_parquet(OUT/'prepared'/f'{zone}__{name}.parquet')
            manifest.append(dict(zone=zone,weather_model=name,source_model=GFS,points=list(points),covariates=list(wide.columns),role='coverage_control'))
        era = models['era5']
        for model, wide in models.items():
            if model=='era5': continue
            for point in [int(c.split('_p')[-1]) for c in wide.columns if c.startswith('speed')]:
                cols = [f'{f}_p{point}' for f in ['speed','sin','cos']]
                if not set(cols).issubset(era.columns):
                    continue
                x, y = wide[cols], era[cols]
                for year in [2024,2025]:
                    mask = (INDEX.year==year) & x.notna().all(axis=1) & y.notna().all(axis=1)
                    a,b = x.loc[mask].to_numpy(), y.loc[mask].to_numpy()
                    if not len(a): continue
                    delta = a[:,0]-b[:,0]
                    angle = np.rad2deg(np.arccos(np.clip(a[:,1]*b[:,1]+a[:,2]*b[:,2],-1,1)))
                    vector = np.sqrt((a[:,0]*a[:,1]-b[:,0]*b[:,1])**2+(a[:,0]*a[:,2]-b[:,0]*b[:,2])**2)
                    wind = (a[:,0]>=1)&(b[:,0]>=1)
                    upstream.append(dict(zone=zone,weather_model=model,point=point,year=year,n=len(a),
                        speed_mae=np.abs(delta).mean(),speed_rmse=np.sqrt(np.mean(delta**2)),speed_bias=delta.mean(),
                        direction_mae_deg=angle[wind].mean() if wind.any() else np.nan,vector_rmse=np.sqrt(np.mean(vector**2)),
                        reference='ERA5 reanalysis proxy; model grid cells differ'))
        print(f'Prepared {zone}: {len(models)} weather models', flush=True)
    for name, rows in [('weather_point_coverage.csv',coverage),
                       ('supplied_100m_conversion_audit.csv',height_audit),
                       ('weather_errors_vs_era5.csv',upstream),
                       ('entsoe_source_audit.csv',target_audit),
                       ('conflicting_weather_series.csv',duplicates)]:
        merge_zone_audit(name,rows,selected_zones)
    pd.concat([pd.read_csv(p).assign(source_file=p.name) for p in WEATHER.glob('*offshore_missing_data.csv')]).to_csv(OUT/'spatial_exclusions.csv',index=False)
    if (OUT/'manifest.json').exists():
        prior=json.loads((OUT/'manifest.json').read_text())
        manifest=[item for item in prior if item['zone'] not in selected_zones]+manifest
    save_json(OUT/'manifest.json',manifest)
    save_json(OUT/'experiment_config.json', dict(zones=ZONES,excluded_zones=['ES'],years=[2024,2025],
        forecast_origin='18:00 Europe/Brussels daily',horizon=24,delivery_year_filter='UTC 2024 and 2025',
        as_of_availability='unknown: no issue time or lead time in supplied files',units='as supplied; provisionally m/s, confirm API request',
        actual_policy='exclude Actual Consumption; prefer Actual Aggregated; use legacy generation observations for gaps; hourly mean; never impute test actuals; historical context only interpolate gaps up to 48 hours',
        fill_policy='within each context/future window separately; interpolate at most 3 consecutive missing covariate hours; no bridging long gaps',
        height_policy='preserve supplied 100m (some already estimated); missing 100m uses log-height interpolation if 80/120 present, otherwise alpha=.11 power law; direction circular interpolation or nearest height',
        contexts=dict(ridge=2208,xgboost=720,chronos2=2160,timesfm3=2208,t0_gamma=2208,timestral=2208),
        ridge_status='supplementary dashboard baseline; no historical offshore Ridge optimum exists',
        selection='freeze archived best weather+TSO case; do not tune on new weather comparison test outcomes',
        source_weather=str(WEATHER),source_dashboard=str(DASH)))


def cutoffs():
    # Include Dec 31 2023 to cover Jan 1 2024 before 18:00; report by delivery year.
    days = pd.date_range('2023-12-31','2025-12-31',freq='D')
    return [pd.Timestamp(f'{d.date()} 18:00',tz='Europe/Brussels').tz_convert('UTC') for d in days]


def clean_covariates(frame, max_gap=3):
    # Only fill short gaps, including short edge gaps, within this available window.
    frame = frame.copy()
    for c in frame:
        values = frame[c]
        groups = values.notna().cumsum()
        gap_sizes = values.isna().groupby(groups).transform('sum')
        filled = values.interpolate(limit_direction='both')
        frame[c] = values.where(~(values.isna() & gap_sizes.le(max_gap)),filled)
    return frame


def context_hours(family):
    return 2160 if family=='chronos2' else 720 if family=='xgboost' else 2208


def windows(item, family, max_cutoffs=None):
    target = pd.read_parquet(OUT/'prepared'/f'{item["zone"]}_target.parquet')
    weather = pd.read_parquet(OUT/'prepared'/f'{item["zone"]}__{item["weather_model"]}.parquet')
    data = target.join(weather)
    covs = item['covariates']+['tso_forecast_mw']
    n = context_hours(family)
    if family=='xgboost' and item['zone'] in ['BE','FR','DE']:
        n += 168  # original notebook builds lags first, then keeps 720 training rows
    result, issues = [], []
    for cutoff in cutoffs():
        start = data.index.get_indexer([cutoff])[0]
        context, future = data.iloc[start-n:start].copy(), data.iloc[start:start+24].copy()
        if len(context)!=n or len(future)!=24:
            issues.append(dict(cutoff_utc=cutoff,reason='insufficient_history')); continue
        context[covs] = clean_covariates(context[covs])
        future[covs] = clean_covariates(future[covs])
        # Targets can be filled only within historical context, and only short gaps.
        context[['actual_mw']] = clean_covariates(context[['actual_mw']], max_gap=48)
        if not np.isfinite(context[['actual_mw']+covs].to_numpy()).all() or not np.isfinite(future[covs].to_numpy()).all():
            issues.append(dict(cutoff_utc=cutoff,reason='missing_context_or_future_covariates')); continue
        result.append((cutoff, context, future, covs))
        if max_cutoffs and len(result)>=max_cutoffs: break
    return result, issues


def load_adapter(family, device):
    if family in ['t0_gamma','timestral']:
        from foundation_runtime import FoundationRuntime
        os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',str(OUT/'torchinductor'))
        return FoundationRuntime(family,device,ROOT/'data/model_cache',compile_model=family=='timestral' and device=='mps')
    if family=='timesfm3':
        import timesfm
        return timesfm.TimesFM3Forecaster(checkpoint_path='google/timesfm-3.0-pytorch',device=device,local_files_only=True,per_core_batch_size=16)
    if family=='chronos2':
        from chronos import Chronos2Pipeline
        return Chronos2Pipeline.from_pretrained('amazon/chronos-2',device_map=device,local_files_only=True)
    return None


def predict_batch(family, adapter, batch):
    if family in ['t0_gamma','timestral']:
        contexts=[c.actual_mw.to_numpy('float32') for _,c,_,_ in batch]
        covs=[pd.concat([c[cols],f[cols]]).to_numpy('float32').T for _,c,f,cols in batch]
        return adapter.predict(contexts,covs)
    if family=='timesfm3':
        output=list(adapter.predict_batch(contexts=[c.actual_mw.to_numpy('float32') for _,c,_,_ in batch],horizon=24,
            past_future_covariates=[pd.concat([c[cols],f[cols]]).to_numpy('float32').T for _,c,f,cols in batch],
            ts_ids=[str(f.index[0]) for _,_,f,_ in batch],make_positive=True,use_znorm=True))
        output=[np.asarray(res.forecast).reshape(-1)[:24] for res in output]
        return np.maximum(output,0)
    if family=='chronos2':
        inputs=[dict(target=c.actual_mw.to_numpy('float32'),
                     past_covariates={col:c[col].to_numpy('float32') for col in cols},
                     future_covariates={col:f[col].to_numpy('float32') for col in cols}) for _,c,f,cols in batch]
        output=adapter.predict(inputs,prediction_length=24,batch_size=256,context_length=2160,cross_learning=False)
        qi=list(adapter.quantiles).index(.5)
        return np.maximum(np.stack([p[0,qi,:].cpu().numpy() for p in output]),0)
    if family=='ridge':
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        output=[]
        for _,c,f,cols in batch:
            features=cols+['hour','dayofweek','month','is_weekend']
            model=make_pipeline(StandardScaler(),Ridge(alpha=10.0))
            model.fit(c[features].to_numpy(),c.actual_mw.to_numpy())
            output.append(np.maximum(.65*model.predict(f[features].to_numpy())+.35*f.tso_forecast_mw.to_numpy(),0))
        return np.stack(output)
    if family=='xgboost':
        return np.stack([xgb_predict(c,f,cols) for _,c,f,cols in batch])
    raise ValueError(family)


def xgb_predict(c,f,cols):
    """Preserve original zone-specific notebook hyperparameters and lag policy."""
    import xgboost as xgb
    zone = c.attrs.get('zone','BE')
    old = zone in ['BE','FR','DE']
    y=c.actual_mw.to_numpy()
    n=len(c)
    if old:
        dt=c.index.tz_convert('Europe/Brussels')
        calendar=np.column_stack([np.sin(2*np.pi*dt.hour/24),np.cos(2*np.pi*dt.hour/24),
            np.sin(2*np.pi*dt.dayofyear/366),np.cos(2*np.pi*dt.dayofyear/366),dt.month,np.zeros(n)])
        lags=[1,2,24,48,168]
    else:
        calendar=np.column_stack([np.ones(n),c.index.hour,c.index.dayofweek,c.index.month])
        lags=[1,24,168]
    ys=pd.Series(y)
    lagcols=[ys.shift(lag).to_numpy() for lag in lags]
    rolling=[ys.shift(1).rolling(w,min_periods=1 if old else (12 if w==24 else 24)).mean().to_numpy() for w in [24,168]]
    x=np.column_stack([calendar,*lagcols,*rolling,c[cols].to_numpy()])
    valid=np.isfinite(x).all(axis=1)&np.isfinite(y)
    x,ytrain=x[valid][-720:],y[valid][-720:]
    params=dict(objective='reg:squarederror',tree_method='hist',nthread=1,seed=42,verbosity=0)
    if old:
        params.update(max_depth=2,eta=.06,subsample=.8,colsample_bytree=.8,min_child_weight=10,reg_lambda=10,max_bin=64)
        rounds=80
    else:
        params.update(max_depth=4,eta=.05,subsample=.9,colsample_bytree=.9,reg_lambda=1,reg_alpha=0)
        rounds=120
    model=xgb.train(params,xgb.DMatrix(x.astype('float32'),label=ytrain.astype('float32')),num_boost_round=rounds)
    hist=list(y)
    predictions=[]
    # New-zone archived notebook uses fixed history lags for all 24 steps.
    for h,ts in enumerate(f.index,1):
        if old:
            dt=ts.tz_convert('Europe/Brussels')
            cal=[np.sin(2*np.pi*dt.hour/24),np.cos(2*np.pi*dt.hour/24),np.sin(2*np.pi*dt.dayofyear/366),np.cos(2*np.pi*dt.dayofyear/366),dt.month,h]
        else:
            cal=[h,ts.hour,ts.dayofweek,ts.month]
        row=cal+[hist[-lag] for lag in lags]+[np.mean(hist[-w:]) for w in [24,168]]+list(f.loc[ts,cols])
        pred=max(float(model.inplace_predict(np.asarray([row],dtype='float32'))[0]),0)
        predictions.append(pred)
        if old: hist.append(pred)
    return np.asarray(predictions)


def run(args):
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    if any((OUT/'forecasts').glob('*/all.parquet')):
        raise RuntimeError('The published forecast bundle is read-only. Use a fresh WEATHER_STUDY_OUTPUT directory and run prepare before inference.')
    if args.family not in ['ridge','xgboost']:
        import torch
        torch.set_num_threads(4)
    manifest=json.loads((OUT/'manifest.json').read_text())
    items=[i for i in manifest if i['zone'] in args.zones.split(',') and (not args.weather_models or i['weather_model'] in args.weather_models.split(','))]
    adapter=load_adapter(args.family,args.device)
    for item in items:
        label=f'{args.family}__{item["zone"]}__{item["weather_model"]}'
        folder=OUT/'forecasts'/label
        folder.mkdir(exist_ok=True)
        status_path=OUT/'status'/f'{label}.json'
        if not args.max_cutoffs and status_path.exists():
            previous=json.loads(status_path.read_text())
            if (not previous.get('limited_run',True)
                and previous['saved']==previous['eligible']
                and len(list(folder.glob('*.parquet')))==previous['saved']):
                print(f'Skip complete {label}: {previous["saved"]} cutoffs',flush=True)
                continue
        started=time.time()
        ws,issues=windows(item,args.family,args.max_cutoffs)
        pd.DataFrame(issues,columns=['cutoff_utc','reason']).to_csv(OUT/'status'/f'{label}_issues.csv',index=False)
        done={p.stem for p in folder.glob('*.parquet')}
        pending=[w for w in ws if w[0].strftime('%Y%m%dT%H') not in done]
        print(f'{label}: eligible={len(ws)}, saved={len(done)}, pending={len(pending)}',flush=True)
        for start in range(0,len(pending),args.batch_size):
            batch=pending[start:start+args.batch_size]
            for _,context,_,_ in batch: context.attrs['zone']=item['zone']
            predictions=predict_batch(args.family,adapter,batch)
            for (cutoff,c,f,cols),pred in zip(batch,predictions,strict=True):
                if len(pred)!=24 or not np.isfinite(pred).all(): raise ValueError('Invalid prediction')
                result=pd.DataFrame(dict(zone=item['zone'],weather_model=item['weather_model'],family=args.family,
                    cutoff_utc=cutoff,timestamp=f.index,horizon=np.arange(24),forecast_mw=pred,
                    actual_mw=f.actual_mw.to_numpy(),tso_forecast_mw=f.tso_forecast_mw.to_numpy(),
                    persistence_mw=c.actual_mw.iloc[-24:].to_numpy(),points=','.join(map(str,item['points']))))
                file=folder/(cutoff.strftime('%Y%m%dT%H')+'.parquet')
                temp=file.with_suffix('.tmp');result.to_parquet(temp,index=False);temp.replace(file)
            status=dict(eligible=len(ws),saved=len(list(folder.glob('*.parquet'))),excluded=len(issues),
                seconds=time.time()-started,limited_run=bool(args.max_cutoffs),updated_utc=pd.Timestamp.now(tz='UTC'))
            save_json(OUT/'status'/f'{label}.json',status)
            if start % (args.batch_size*10)==0: print(label,status,flush=True)
        save_json(OUT/'status'/f'{label}.json',dict(eligible=len(ws),saved=len(list(folder.glob('*.parquet'))),
            excluded=len(issues),seconds=time.time()-started,limited_run=bool(args.max_cutoffs),updated_utc=pd.Timestamp.now(tz='UTC')))
        print(f'Finished {label} in {time.time()-started:.1f}s',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('--family',choices=FAMILIES,default='ridge')
    parser.add_argument('--zones',default=','.join(ZONES))
    parser.add_argument('--weather-models')
    parser.add_argument('--max-cutoffs',type=int)
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.zones.split(','))
    else:run(args)


if __name__=='__main__':main()
