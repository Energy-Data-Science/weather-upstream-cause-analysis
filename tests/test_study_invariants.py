from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compare_offshore_weather_models import normalize_height,clean_covariates,ZONES
from plot_direction_power_comparisons import angular_error
from report_offshore_weather_comparison import metrics

def test_circular_direction_errors():
    assert np.allclose(angular_error(np.array([359,1,0,90]),np.array([1,359,180,90])),[2,2,180,0])

def test_height_interpolation_preserves_supplied_100m():
    d=pd.DataFrame({'wind_speed_100m':[9.,np.nan,np.nan], 'wind_direction_100m':[350.,np.nan,np.nan],
      'wind_speed_80m':[2.,8.,8.], 'wind_speed_120m':[20.,12.,np.nan],
      'wind_direction_80m':[359.,359.,270.], 'wind_direction_120m':[1.,1.,np.nan]})
    x=normalize_height(d)
    assert x.speed.iloc[0]==9
    assert 8<x.speed.iloc[1]<12
    assert np.isclose(x.speed.iloc[2],8*(100/80)**.11)
    angle=np.rad2deg(np.arctan2(x.sin.iloc[1],x.cos.iloc[1]))%360
    assert min(angle,360-angle)<2

def test_long_gaps_remain_missing():
    x=clean_covariates(pd.DataFrame({'x':[1.,np.nan,np.nan,np.nan,np.nan,6.]}),max_gap=3)
    assert x.x.iloc[1:5].isna().all()

def test_mae_ratio_sign():
    actual=np.array([0.,10.]);gfs=np.array([2.,8.]);candidate=np.array([1.,9.])
    assert metrics(actual,candidate)['mae']/metrics(actual,gfs)['mae']==.5

def test_scope_and_presented_exhibits():
    import hashlib,json
    root=Path(__file__).resolve().parents[1]
    assert ZONES==['BE','DE','FR','DK1','DK2','PT']
    for r in json.loads((root/'config/presented_figures.json').read_text()):
        assert hashlib.sha256((root/r['path']).read_bytes()).hexdigest()==r['sha256']
