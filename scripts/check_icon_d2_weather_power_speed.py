"""Weather and power MAE changes on exactly matched generation evaluation samples."""
from plot_weather_power_improvements import BASE
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

DEST=BASE/'icon_d2_evaluation_audit'
KEYS=['cutoff_utc','timestamp','horizon']

def main():
    summary=pd.read_csv(BASE/'downstream_matched_vs_gfs.csv',dtype={'year':str})
    allrows=[];audits=[]
    for family in ['timesfm3','timestral']:
        cases=summary[summary.family.eq(family)&summary.weather_model.eq('icon_d2')&summary.year.eq('2024-2025')&summary.both_series_complete&summary.mae_change_pct.lt(0)&~summary.zone.eq('NL')]
        for case in cases.itertuples():
            frames=[]
            for model in ['icon_d2',case.gfs_control]:
                paths=sorted((BASE/'forecasts'/f'{family}__{case.zone}__{model}').glob('*.parquet'))
                frames.append(pq.read_table([str(p) for p in paths],columns=KEYS+['forecast_mw','actual_mw']).to_pandas())
            d=frames[0].merge(frames[1][KEYS+['forecast_mw','actual_mw']],on=KEYS,validate='one_to_one',suffixes=('','_gfs'))
            assert np.allclose(d.actual_mw,d.actual_mw_gfs,equal_nan=True)
            d=d[d.timestamp.dt.year.isin([2024,2025])].dropna(subset=['actual_mw','forecast_mw','forecast_mw_gfs']).copy()
            cols=[f'speed_p{p}' for p in str(case.points).split(',')]
            era=pd.read_parquet(BASE/'prepared'/f'{case.zone}__era5.parquet')[cols]
            icon=pd.read_parquet(BASE/'prepared'/f'{case.zone}__icon_d2.parquet')[cols]
            gfs=pd.read_parquet(BASE/'prepared'/f'{case.zone}__{case.gfs_control}.parquet')[cols]
            valid=era.notna().all(axis=1)&icon.notna().all(axis=1)&gfs.notna().all(axis=1)
            w=pd.DataFrame({'reference_speed':era.mean(axis=1),
                'weather_icon_ae':(icon-era).abs().mean(axis=1),
                'weather_gfs_ae':(gfs-era).abs().mean(axis=1),
                'spatialmean_icon_ae':(icon.mean(axis=1)-era.mean(axis=1)).abs(),
                'spatialmean_gfs_ae':(gfs.mean(axis=1)-era.mean(axis=1)).abs()}).where(valid)
            before=len(d)
            d=d.join(w,on='timestamp').dropna(subset=list(w.columns))
            audits.append(dict(family=family,zone=case.zone,power_rows_before=before,matched_rows=len(d),excluded_weather_rows=before-len(d)))
            d['power_icon_ae']=(d.forecast_mw-d.actual_mw).abs()
            d['power_gfs_ae']=(d.forecast_mw_gfs-d.actual_mw).abs()
            d['zone']=case.zone;d['family']=family
            d['speed_bin']=np.floor(d.reference_speed).astype(int)
            allrows.append(d)
    matched=pd.concat(allrows,ignore_index=True)
    matched.to_parquet(DEST/'icon_d2_weather_power_matched_samples.parquet',index=False)
    pd.DataFrame(audits).to_csv(DEST/'weather_power_speed_support_audit.csv',index=False)
    rows=[]
    for keys,g in matched.groupby(['family','zone','speed_bin']):
        row=dict(family=keys[0],zone=keys[1],speed_lo=keys[2],speed_hi=keys[2]+1,n=len(g))
        for kind in ['weather','power','spatialmean']:
            a,b=g[f'{kind}_icon_ae'].mean(),g[f'{kind}_gfs_ae'].mean()
            row.update({f'{kind}_icon_mae':a,f'{kind}_gfs_mae':b,f'{kind}_change_pct':100*(a/b-1) if b>0 else np.nan})
        rows.append(row)
    pd.DataFrame(rows).to_csv(DEST/'weather_power_speed_by_zone.csv',index=False)
    pooled=[]
    for (family,band),g in matched.groupby(['family','speed_bin']):
        row=dict(family=family,speed_lo=band,speed_hi=band+1,wind_speed=g.reference_speed.mean(),n=len(g),origins=g.cutoff_utc.nunique(),zones=g.zone.nunique())
        for kind in ['weather','power','spatialmean']:
            a,b=g[f'{kind}_icon_ae'].mean(),g[f'{kind}_gfs_ae'].mean()
            row.update({f'{kind}_icon_mae':a,f'{kind}_gfs_mae':b,f'{kind}_change_pct':100*(a/b-1) if b>0 else np.nan,f'{kind}_absolute_change':a-b})
        row['plotted']=row['n']>=100 and row['origins']>=10
        pooled.append(row)
    pooled=pd.DataFrame(pooled);pooled.to_csv(DEST/'icon_d2_weather_power_speed_bins.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(13,6.2),sharex=True,sharey=True)
    scale=350/pooled.n.max()
    for ax,family in zip(axes,['timesfm3','timestral']):
        g=pooled[pooled.family.eq(family)&pooled.plotted]
        for kind,color,label in [('weather','#0072B2','Wind-speed MAE'),('power','#D55E00','Generation MAE')]:
            ax.plot(g.wind_speed,g[f'{kind}_change_pct'],color=color,alpha=.5,lw=1)
            ax.scatter(g.wind_speed,g[f'{kind}_change_pct'],s=g.n*scale,color=color,alpha=.85,label=label,zorder=3,edgecolors='white',linewidths=.5)
        ax.axhline(0,color='#555555',lw=.8);ax.axvspan(5,8,color='#999999',alpha=.12)
        ax.grid(alpha=.15);ax.set_title(family,fontsize=14)
        ax.set_xlabel('ERA5 100 m wind speed (m/s, provisional)')
    axes[0].set_ylabel('MAE change versus GFS (%)')
    axes[1].legend(loc='lower left',frameon=False)
    fig.suptitle('ICON-D2: wind-speed and generation MAE changes on matched samples',fontsize=15)
    size_counts=[500,2000,5000]
    size_handles=[axes[0].scatter([],[],s=n*scale,color='#777777',alpha=.7,label=f'{n:,} samples') for n in size_counts]
    fig.legend(handles=size_handles,loc='lower center',bbox_to_anchor=(.5,.015),ncol=3,frameon=False,title='Bubble area represents matched forecast-hour sample count')
    fig.tight_layout(rect=[0,.15,.99,.93])
    for ext in ['png','pdf']:fig.savefig(DEST/f'icon_d2_weather_vs_power_mae_by_speed.{ext}',dpi=180)
    plt.close(fig)
    print(pooled[pooled.plotted][['family','speed_lo','n','weather_change_pct','power_change_pct','spatialmean_change_pct']].round(3).to_string(index=False))
    print('REGIME SUMMARIES:')
    for (family,),g in matched.groupby(['family']):
        for lo,hi in [(0,100),(2,4),(5,8),(8,12),(12,16),(16,100)]:
            x=g[g.reference_speed.ge(lo)&g.reference_speed.lt(hi)]
            print(family,lo,hi,len(x),{k:round(100*(x[f'{k}_icon_ae'].mean()/x[f'{k}_gfs_ae'].mean()-1),3) for k in ['weather','power']})
    print(pd.DataFrame(audits).to_string(index=False))
if __name__=='__main__':main()
