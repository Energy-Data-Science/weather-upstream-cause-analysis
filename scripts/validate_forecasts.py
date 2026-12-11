"""Check all released forecasts and reproduce their matched GFS/TSO MAEs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/weather_model_comparison_2024_2025'
KEYS=['cutoff_utc','timestamp','horizon']
def main():
    index=pd.read_csv(ROOT/'config/forecast_archive_index.csv')
    scores=pd.read_csv(OUT/'downstream_matched_vs_gfs.csv',dtype={'year':str})
    cache={}
    for r in index.itertuples():
        d=pd.read_parquet(OUT/'forecasts'/r.configuration/'all.parquet')
        assert len(d)==r.rows and d.cutoff_utc.nunique()==r.origins,r.configuration
        assert not d.duplicated(KEYS).any(),r.configuration
        assert d.groupby('cutoff_utc').size().eq(24).all(),r.configuration
        assert (d.timestamp==d.cutoff_utc+pd.to_timedelta(d.horizon,unit='h')).all(),r.configuration
        assert np.isfinite(d.forecast_mw).all(),r.configuration
        cache[r.configuration]=d
    tested=0
    for r in scores[scores.year.eq('2024-2025')].itertuples():
        a=cache[f'{r.family}__{r.zone}__{r.weather_model}']
        b=cache[f'{r.family}__{r.zone}__{r.gfs_control}']
        d=a.merge(b[KEYS+['forecast_mw','actual_mw']],on=KEYS,validate='one_to_one',suffixes=('','_gfs'))
        assert np.allclose(d.actual_mw,d.actual_mw_gfs,equal_nan=True)
        d=d[d.timestamp.dt.year.isin([2024,2025])].dropna(subset=['actual_mw','actual_mw_gfs'])
        assert len(d)==r.n
        assert np.isclose((d.forecast_mw-d.actual_mw).abs().mean(),r.mae,rtol=1e-10)
        assert np.isclose((d.forecast_mw_gfs-d.actual_mw).abs().mean(),r.gfs_mae,rtol=1e-10)
        assert np.isclose((d.tso_forecast_mw-d.actual_mw).abs().mean(),r.tso_mae,rtol=1e-10)
        tested+=1
    print(f'Validated {len(index)} configurations and {tested} pooled matched comparisons')
if __name__=='__main__':main()
