"""Independent saved-prediction audit of ICON-D2 versus spatially matched GFS."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from compare_offshore_weather_models import OUT

DEST=OUT/'icon_d2_evaluation_audit'
KEYS=['cutoff_utc','timestamp','horizon']

def main():
    DEST.mkdir(exist_ok=True)
    saved=pd.read_csv(OUT/'downstream_matched_vs_gfs.csv',dtype={'year':str})
    selected=saved[saved.weather_model.eq('icon_d2') & saved.family.isin(['timesfm3','timestral']) & saved.year.eq('2024-2025') & ~saved.zone.eq('NL')]
    checks=[];scores=[];joined_frames={}
    for r in selected.itertuples():
        frames=[]
        for model in ['icon_d2',r.gfs_control]:
            paths=sorted((OUT/'forecasts'/f'{r.family}__{r.zone}__{model}').glob('*.parquet'))
            d=pq.read_table([str(p) for p in paths]).to_pandas()
            assert not d.duplicated(KEYS).any()
            assert np.isfinite(d.forecast_mw).all()
            expected=d.cutoff_utc+pd.to_timedelta(d.horizon,unit='h')
            assert d.timestamp.equals(expected.rename('timestamp'))
            assert d.groupby('cutoff_utc').size().eq(24).all()
            frames.append(d[d.timestamp.dt.year.isin([2024,2025])])
        a,b=frames
        d=a.merge(b[KEYS+['forecast_mw','actual_mw','tso_forecast_mw','points']],on=KEYS,validate='one_to_one',suffixes=('','_gfs'))
        assert (d.actual_mw.isna()==d.actual_mw_gfs.isna()).all()
        assert np.allclose(d.actual_mw,d.actual_mw_gfs,equal_nan=True)
        assert np.allclose(d.tso_forecast_mw,d.tso_forecast_mw_gfs,equal_nan=True)
        assert d.points.eq(d.points_gfs).all()
        target=pd.read_parquet(OUT/'prepared'/f'{r.zone}_target.parquet')
        assert np.allclose(d.actual_mw,target.actual_mw.reindex(pd.DatetimeIndex(d.timestamp)).to_numpy(),equal_nan=True)
        d=d.dropna(subset=['actual_mw','forecast_mw','forecast_mw_gfs']).copy()
        d['ae_candidate']=(d.forecast_mw-d.actual_mw).abs()
        d['ae_gfs']=(d.forecast_mw_gfs-d.actual_mw).abs()
        joined_frames[(r.family,r.zone)]=d
        c,g=d.ae_candidate.mean(),d.ae_gfs.mean()
        assert np.isclose(c,r.mae,rtol=1e-12) and np.isclose(g,r.gfs_mae,rtol=1e-12)
        assert len(d)==r.n and d.cutoff_utc.nunique()==r.cutoffs
        checks.append(dict(zone=r.zone,family=r.family,n=len(d),origins=d.cutoff_utc.nunique(),actual_missing=len(a.merge(b[KEYS],on=KEYS))-len(d),candidate_origins=a.cutoff_utc.nunique(),gfs_origins=b.cutoff_utc.nunique(),first=str(d.timestamp.min()),last=str(d.timestamp.max()),points=r.points,all_checks_pass=True))
        for year in ['2024-2025','2024','2025']:
            x=d if year=='2024-2025' else d[d.timestamp.dt.year.eq(int(year))]
            c,g=x.ae_candidate.mean(),x.ae_gfs.mean()
            calendar=pd.date_range(x.cutoff_utc.min().floor('D'),x.cutoff_utc.max().floor('D'),freq='D')
            daily=x.groupby(x.cutoff_utc.dt.floor('D'))[['ae_candidate','ae_gfs']].sum().reindex(calendar,fill_value=0)
            values=daily.to_numpy();n=len(values);rng=np.random.default_rng(20261104)
            boots=[]
            for _ in range(2000):
                starts=rng.integers(0,n,size=int(np.ceil(n/7)))
                idx=np.concatenate([(s+np.arange(7))%n for s in starts])[:n]
                sums=values[idx].sum(axis=0)
                if sums[1]>0:boots.append(100*(sums[0]/sums[1]-1))
            lo,hi=np.quantile(boots,[.025,.975])
            scores.append(dict(zone=r.zone,family=r.family,year=year,n=len(x),origins=x.cutoff_utc.nunique(),mae=c,gfs_mae=g,mae_change_pct=100*(c/g-1),change_ci025=lo,change_ci975=hi,daily_win_pct=100*x.groupby('cutoff_utc').apply(lambda t:t.ae_candidate.mean()<t.ae_gfs.mean(),include_groups=False).mean()))
    pd.DataFrame(checks).to_csv(DEST/'pairing_and_integrity_checks.csv',index=False)
    scores=pd.DataFrame(scores);scores.to_csv(DEST/'independently_recomputed_scores.csv',index=False)
    # Sensitivity: retain identical origin sets across all five evaluated zones.
    common_rows=[]
    for family in ['timesfm3','timestral']:
        items=[(z,d) for (f,z),d in joined_frames.items() if f==family]
        common=set.intersection(*(set(d.cutoff_utc) for z,d in items))
        for zone,d in items:
            x=d[d.cutoff_utc.isin(common)]
            common_rows.append(dict(family=family,zone=zone,n=len(x),origins=x.cutoff_utc.nunique(),mae_change_pct=100*(x.ae_candidate.mean()/x.ae_gfs.mean()-1)))
    pd.DataFrame(common_rows).to_csv(DEST/'common_origin_sensitivity.csv',index=False)
    (DEST/'README.md').write_text('Independent audit of saved ICON-D2 and matched GFS predictions.\n\nChecks: unique cutoff/timestamp/horizon keys; 24 predictions per saved origin; timestamp=cutoff+horizon; identical spatial point sets, actuals and TSO values; actuals match the prepared target; finite predictions; scores and counts reproduce saved report.\n\nIntervals use 2,000 circular 7-calendar-day block resamples of paired hourly absolute-error sums. Annual and common-origin sensitivities are supplied. These are retrospective, pointwise intervals and do not correct for multiple comparisons or historical configuration selection. Weather forecast issue-time and TSO vintage provenance remains unverified.\n')
    print(scores[scores.year.eq('2024-2025')].round(3).to_string(index=False))
    print('ANNUAL:')
    print(scores[~scores.year.eq('2024-2025')][['family','zone','year','mae_change_pct']].round(3).to_string(index=False))
    print('COMMON ORIGINS:')
    print(pd.DataFrame(common_rows).round(3).to_string(index=False))
    print('All integrity checks passed:',DEST)
if __name__=='__main__':main()
