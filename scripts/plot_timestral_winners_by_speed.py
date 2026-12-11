"""Saved paired generation MAE changes by ERA5 speed for overall winning cases."""
from plot_weather_power_improvements import BASE, ORDER, COLORS, MARKERS, WEATHER_LABELS, FIGURE_ZONES
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

KEYS=['cutoff_utc','timestamp','horizon']
OUT=BASE/'weather_power_improvement_figures'

def main():
    scores=pd.read_csv(BASE/'downstream_matched_vs_gfs.csv',dtype={'year':str})
    selected=scores[scores.family.eq('timestral') & scores.year.eq('2024-2025') & scores.zone.isin(FIGURE_ZONES) & scores.role.eq('forecast_candidate') & scores.both_series_complete & scores.mae_change_pct.lt(0)].copy()
    selected.to_csv(OUT/'timestral_selected_winning_cases.csv',index=False)
    cache={}
    def forecasts(zone,model):
        key=(zone,model)
        if key not in cache:
            files=sorted((BASE/'forecasts'/f'timestral__{zone}__{model}').glob('*.parquet'))
            d=pq.read_table([str(f) for f in files],columns=KEYS+['forecast_mw','actual_mw']).to_pandas()
            assert not d.duplicated(KEYS).any()
            cache[key]=d[d.timestamp.dt.year.isin([2024,2025])]
        return cache[key]
    rows=[]
    daily_rows=[]
    hourly_frames=[]
    for case in selected.itertuples():
        d=forecasts(case.zone,case.weather_model).merge(forecasts(case.zone,case.gfs_control)[KEYS+['forecast_mw']],on=KEYS,suffixes=('','_gfs'),validate='one_to_one')
        era=pd.read_parquet(BASE/'prepared'/f'{case.zone}__era5.parquet')
        points=[int(p) for p in str(case.points).split(',')]
        cols=[f'speed_p{p}' for p in points if f'speed_p{p}' in era]
        ref=era[cols].mean(axis=1).where(era[cols].notna().all(axis=1)).rename('reference_speed')
        d=d.join(ref,on='timestamp').replace([np.inf,-np.inf],np.nan).dropna(subset=['forecast_mw','forecast_mw_gfs','actual_mw','reference_speed'])
        d['candidate_ae']=(d.forecast_mw-d.actual_mw).abs()
        d['gfs_ae']=(d.forecast_mw_gfs-d.actual_mw).abs()
        h=d[['reference_speed','candidate_ae','gfs_ae','cutoff_utc']].copy()
        h['zone']=case.zone
        h['weather_model']=case.weather_model
        hourly_frames.append(h)
        for cutoff,g in d.groupby('cutoff_utc'):
            a,b=g.candidate_ae.mean(),g.gfs_ae.mean()
            if b<=0:continue
            daily_rows.append(dict(zone=case.zone,weather_model=case.weather_model,cutoff_utc=cutoff,
                wind_speed=g.reference_speed.mean(),n=len(g),candidate_mae=a,gfs_mae=b,
                mae_change_pct=100*(a/b-1),mae_change_mw=a-b))
        d['speed_bin']=pd.cut(d.reference_speed,bins=np.arange(0,42,2),right=False)
        for band,g in d.groupby('speed_bin',observed=True):
            if len(g)<100 or g.cutoff_utc.nunique()<10:continue
            a,b=g.candidate_ae.mean(),g.gfs_ae.mean()
            rows.append(dict(zone=case.zone,weather_model=case.weather_model,speed_lo=band.left,speed_hi=band.right,wind_speed=g.reference_speed.mean(),n=len(g),cutoffs=g.cutoff_utc.nunique(),candidate_mae=a,gfs_mae=b,mae_change_mw=a-b,mae_change_pct=100*(a/b-1),overall_mae_change_pct=case.mae_change_pct,reference_points=','.join(map(str,[p for p in points if f'speed_p{p}' in era]))))
    data=pd.DataFrame(rows)
    data.to_csv(OUT/'timestral_winning_cases_by_wind_speed.csv',index=False)
    daily=pd.DataFrame(daily_rows)
    daily.to_csv(OUT/'timestral_daily_winning_configurations_by_speed.csv',index=False)
    fig,axes=plt.subplots(2,4,figsize=(17,9),sharex=True,sharey=True)
    zone_colors=['#0072B2','#E69F00','#009E73','#CC79A7','#7851A9','#D55E00']
    for ax,model in zip(axes.flat,ORDER[1:]):
        ax.axhline(0,color='#444444',lw=1);ax.grid(alpha=.18)
        subset=daily[daily.weather_model.eq(model)]
        for zone,color in zip(FIGURE_ZONES,zone_colors):
            d=subset[subset.zone.eq(zone)]
            ax.scatter(d.wind_speed,d.mae_change_pct,c=color,s=9,alpha=.23,linewidths=0,rasterized=True)
        ax.set_title(f'{WEATHER_LABELS[model]}\n{len(subset):,} daily zone–origin pairs',fontsize=12)
        ax.set_yscale('symlog',linthresh=10)
        ax.set_yticks([-100,-50,-10,0,10,50,100,500,1000])
        from matplotlib.ticker import ScalarFormatter
        ax.yaxis.set_major_formatter(ScalarFormatter())
    fig.suptitle('Timestral: daily power MAE change versus wind speed, pooled bidding zones',fontsize=18,y=.98)
    fig.supxlabel('Daily forecast-window mean ERA5 100 m wind speed (m/s, provisional)',y=.16)
    fig.supylabel('Daily offshore generation MAE change versus GFS (%)',x=.01)
    handles=[Line2D([],[],color=c,marker='o',linestyle='None',label=z,markersize=7) for z,c in zip(FIGURE_ZONES,zone_colors)]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.09),ncol=6,frameon=False)
    fig.subplots_adjust(left=.075,right=.985,top=.86,bottom=.24,hspace=.30,wspace=.14)
    for ext in ['png','pdf']:fig.savefig(OUT/f'timestral_daily_power_mae_by_speed_model_panels.{ext}',dpi=180)
    plt.close(fig)
    hourly=pd.concat(hourly_frames,ignore_index=True)
    hourly['speed_bin']=np.floor(hourly.reference_speed).astype(int)
    pooled=[]
    for (model,band),g in hourly.groupby(['weather_model','speed_bin']):
        a,b=g.candidate_ae.mean(),g.gfs_ae.mean()
        if b<=0:continue
        pooled.append(dict(weather_model=model,speed_lo=band,speed_hi=band+1,
            wind_speed=g.reference_speed.mean(),n=len(g),origins=g.cutoff_utc.nunique(),
            zones=g.zone.nunique(),candidate_mae=a,gfs_mae=b,mae_change_pct=100*(a/b-1)))
    bubbles=pd.DataFrame(pooled)
    bubbles['plotted']=(bubbles.n>=100)&(bubbles.origins>=10)
    bubbles.to_csv(OUT/'timestral_pooled_speed_bin_mae.csv',index=False)
    shown=bubbles[bubbles.plotted]
    scale=600/shown.n.max()
    fig,axes=plt.subplots(2,4,figsize=(17,8.5),sharex=True,sharey=True)
    for ax,model,color in zip(axes.flat,ORDER[1:],COLORS[1:]):
        d=shown[shown.weather_model.eq(model)]
        ax.axhline(0,color='#555555',lw=1)
        ax.grid(alpha=.18)
        inside=d[d.mae_change_pct<=10]
        ax.scatter(inside.wind_speed,inside.mae_change_pct,s=inside.n*scale,c=color,alpha=.8,edgecolors='white',linewidths=.6,zorder=3)
        for point in d[d.mae_change_pct>10].itertuples():
            ax.scatter(point.wind_speed,9.4,s=point.n*scale,c=color,marker='^',edgecolors='white',linewidths=.6,zorder=4)
            ax.annotate(f'{point.mae_change_pct:.1f}%',(point.wind_speed,9.4),xytext=(0,-15),textcoords='offset points',ha='center',fontsize=8,color=color)
        ax.set_ylim(bottom=min(-18, float(shown.mae_change_pct.min())-2), top=10)
        ax.set_title(WEATHER_LABELS[model],fontsize=13)
    fig.suptitle('Timestral: power MAE change by wind speed, pooled bidding zones',fontsize=18,y=.97)
    fig.supxlabel('ERA5 100 m wind speed (m/s, provisional)',y=.17)
    fig.supylabel('Offshore generation MAE change versus GFS (%)',x=.01)
    counts=[1000,5000,10000]
    handles=[plt.scatter([],[],s=n*scale,c='#777777',alpha=.7,label=f'{n:,} samples') for n in counts]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.075),ncol=3,frameon=False,labelspacing=1.4)
    fig.subplots_adjust(left=.075,right=.985,top=.88,bottom=.25,hspace=.28,wspace=.14)
    for ext in ['png','pdf']:fig.savefig(OUT/f'timestral_pooled_speed_bubbles_by_model.{ext}',dpi=180)
    plt.close(fig)
    print(f'{len(shown)} bubbles; {int(shown.n.sum())} matched forecast-hour samples')
    print(f'{len(selected)} selected combinations; {len(daily)} daily zone-origin pairs; {daily.cutoff_utc.nunique()} distinct origins')
    print(daily.mae_change_pct.describe().to_string())
if __name__=='__main__':main()
