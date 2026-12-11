"""Direct weather verification and signed weather-error/power-error figures.

All calculations are retrospective comparisons against an ERA5 proxy. Saved power
forecasts include both weather and TSO inputs. No inference is rerun here.
"""
from pathlib import Path
import argparse
import json
import os
import numpy as np
import pandas as pd
from compare_offshore_weather_models import OUT as BASE,ZONES,FAMILIES,GFS
from analyze_high_wind_alignment import MODELS,LABELS,EDGES,BIN_LABELS,score,correlation,bootstrap_means
from report_offshore_weather_comparison import WEATHER_LABELS,FIGURE_ZONES

OUT=BASE/'weather_skill_and_bias_figures'
HIGH=BASE/'high_wind_alignment'
MODEL_ORDER=[GFS,'icon_eu','icon_global','icon_d2','meteofrance_arpege_europe',
             'arome_france','meteofrance_arome_france_hd','dmi_harmonie_arome_europe',
             'knmi_harmonie_arome_netherlands']
SOURCE_GUIDE='https://www.energy.gov/cmei/systems/windexchange/small-wind-guidebook'
SOURCE_CURVE='https://www.energy.gov/cmei/wind/articles/how-do-wind-turbines-survive-severe-weather-and-storms'


def plotting():
    os.environ.setdefault('MPLCONFIGDIR',str(BASE/'matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.titlesize':12,'axes.labelsize':10,
                         'pdf.fonttype':42,'savefig.facecolor':'white'})
    return plt


def save(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=170,bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight')


def cube_resource_error(forecast,reference):
    """Unweighted grid resource proxy: average cubes, never cube the bias."""
    forecast=np.asarray(forecast,dtype=float)
    reference=np.asarray(reference,dtype=float)
    return np.mean(forecast**3-reference**3,axis=1)


def weather_verification():
    plt=plotting()
    from matplotlib.colors import LogNorm
    manifest=json.loads((BASE/'manifest.json').read_text())
    rows,audit=[],[]
    for zone in ZONES:
        era=pd.read_parquet(BASE/'prepared'/f'{zone}__era5.parquet')
        entries=[i for i in manifest if i['zone']==zone and i['role']=='forecast_candidate']
        weather={i['weather_model']:pd.read_parquet(BASE/'prepared'/f'{zone}__{i["weather_model"]}.parquet') for i in entries}
        common=[c for c in era if c.startswith('speed_p') and all(c in w for w in weather.values())]
        valid=era.index.year.isin([2024,2025])&era[common].notna().all(axis=1)
        for w in weather.values():valid &= w[common].notna().all(axis=1)
        points=','.join(c.split('_p')[-1] for c in common)
        x=era.loc[valid,common].to_numpy(float).ravel()
        samples={m:w.loc[valid,common].to_numpy(float).ravel() for m,w in weather.items()}
        bound=5*np.ceil(max([np.max(x)]+[np.max(y) for y in samples.values()])/5)
        hist={m:np.histogram2d(x,y,bins=85,range=[[0,bound],[0,bound]])[0] for m,y in samples.items()}
        maximum=max(float(h.max()) for h in hist.values())
        fig,axes=plt.subplots(3,3,figsize=(12,12),sharex=True,sharey=True)
        for model,ax in zip(MODEL_ORDER,axes.flat):
            ax.set_title(WEATHER_LABELS[model])
            ax.set_xlim(0,bound);ax.set_ylim(0,bound);ax.set_aspect('equal',adjustable='box')
            if model not in samples:
                ax.text(.5,.5,'No spatial coverage',transform=ax.transAxes,ha='center',va='center',color='#777777')
                ax.set_facecolor('#f2f2f2');continue
            y=samples[model];s=score(x,y)
            row=dict(zone=zone,weather_model=model,support='all_models_common_points_and_hours',
                     points=points,n_hours=int(valid.sum()),n_point_hours=len(x),**s)
            rows.append(row)
            ax.imshow(np.ma.masked_equal(hist[model].T,0),origin='lower',extent=(0,bound,0,bound),
                      cmap='YlOrRd',norm=LogNorm(vmin=1,vmax=maximum),aspect='equal',rasterized=True)
            ax.plot([0,bound],[0,bound],'--',color='#263238',lw=1,label='1:1')
            slope,intercept=np.polyfit(x,y,1)
            ax.plot([0,bound],[intercept,intercept+slope*bound],color='#1976b5',lw=1,label='OLS')
            ax.text(.03,.97,f'RMSE {s["rmse"]:.2f}  bias {s["bias"]:+.2f}\nforecast $R^2$ {s["r2"]:.3f}  r {s["r"]:.3f}',
                    transform=ax.transAxes,va='top',fontsize=9,bbox={'facecolor':'white','alpha':.9,'edgecolor':'none','pad':2})
            ax.set_xlabel('ERA5 100 m speed (provisional m/s)');ax.set_ylabel('Model 100 m speed (provisional m/s)')
        import matplotlib as mpl
        fig.subplots_adjust(left=.08,right=.91,bottom=.07,top=.91,wspace=.25,hspace=.25)
        cax=fig.add_axes([.93,.23,.015,.51])
        fig.colorbar(mpl.cm.ScalarMappable(norm=LogNorm(vmin=1,vmax=maximum),cmap='YlOrRd'),cax=cax,label='Point-hours per bin')
        fig.suptitle(f'{zone}: weather models directly against ERA5, 2024–2025\nShared points {points}; {int(valid.sum()):,} shared hours; {len(x):,} pooled point-hours\nDashed = perfect forecast; blue = OLS; ERA5 is a reanalysis proxy',fontsize=12,y=.985)
        save(fig,OUT/'weather_calibration'/f'weather_vs_era5_{zone}');plt.close(fig)
        audit.append(dict(zone=zone,support='all_models_common_points_and_hours',points=points,n_hours=int(valid.sum()),
                          first=str(era.index[valid].min()),last=str(era.index[valid].max()),n_point_hours=len(x),n_models=len(weather)))
        # A separate comparison prevents sparse regional archives from shortening GFS/ICON evaluation.
        core=[c for c in era if c.startswith('speed_p') and all(c in weather[m] for m in MODELS)]
        good=era.index.year.isin([2024,2025])&era[core].notna().all(axis=1)
        for model in MODELS:good &= weather[model][core].notna().all(axis=1)
        for model in MODELS:
            s=score(era.loc[good,core].to_numpy(float).ravel(),weather[model].loc[good,core].to_numpy(float).ravel())
            rows.append(dict(zone=zone,weather_model=model,support='gfs_icon_full_reference_support',
                points=','.join(c.split('_p')[-1] for c in core),n_hours=int(good.sum()),n_point_hours=s['n'],**s))
        print(f'Direct weather verification plotted: {zone}',flush=True)
    stats=pd.DataFrame(rows)
    stats.to_csv(OUT/'direct_weather_verification_metrics.csv',index=False)
    pd.DataFrame(audit).to_csv(OUT/'weather_common_support.csv',index=False)
    plot_weather_skill_overviews(stats)


def plot_weather_skill_overviews(stats=None):
    """Redraw overview styling from saved scores without recomputing results."""
    plt=plotting()
    from matplotlib.colors import BoundaryNorm
    if stats is None:
        stats=pd.read_csv(OUT/'direct_weather_verification_metrics.csv')
    for support,models,filename in [('all_models_common_points_and_hours',MODEL_ORDER,'weather_skill_all_models_common_support'),
                                   ('gfs_icon_full_reference_support',MODELS,'weather_skill_gfs_icon_full_reference')]:
        subset=stats[stats.support.eq(support)]
        fig,axes=plt.subplots(1,2,figsize=(15,6 if len(models)>3 else 4))
        for ax,metric,title,palette in [(axes[0],'rmse','RMSE','RdYlBu_r'),
                                       (axes[1],'r2','Forecast $R^2$','RdYlBu')]:
            matrix=subset.pivot(index='weather_model',columns='zone',values=metric).reindex(index=models,columns=FIGURE_ZONES)
            data=matrix.to_numpy()
            boundaries=([1.,1.2,1.25,1.3,1.35,1.4,1.5,1.75,2.,2.3,2.75,3.25]
                        if metric=='rmse' else [0.,.4,.6,.75,.85,.88,.90,.91,.92,.93,1.])
            cmap=plt.get_cmap(palette,len(boundaries)-1)
            norm=BoundaryNorm(boundaries,cmap.N,clip=True)
            ax.set_facecolor('#e7e7e7');im=ax.imshow(data,cmap=cmap,norm=norm,aspect='auto')
            ax.set_xticks(range(len(FIGURE_ZONES)),FIGURE_ZONES);ax.set_yticks(range(len(models)),[WEATHER_LABELS[m] for m in models]);ax.set_title(title)
            for (i,j),value in np.ndenumerate(data):
                rgb=cmap(norm(value))[:3] if np.isfinite(value) else (1,1,1)
                luminance=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
                ax.text(j,i,'—' if not np.isfinite(value) else f'{value:.2f}' if metric=='rmse' else f'{value:.3f}',
                        ha='center',va='center',fontsize=9,
                        color='white' if np.isfinite(value) and luminance<.5 else 'black')
            bar=fig.colorbar(im,ax=ax,shrink=.8,ticks=boundaries,spacing='uniform')
            bar.ax.tick_params(labelsize=8)
        scope='all available models, identical support within each zone' if len(models)>3 else 'GFS / ICON only, full shared ERA5 reference coverage'
        fig.suptitle(f'Direct weather verification against ERA5: {scope}\nPooled point-hour errors; not errors of the spatial mean; speed units provisionally m/s',fontsize=12)
        fig.tight_layout(rect=(0,0,1,.88));save(fig,OUT/filename);plt.close(fig)


def power_regimes(d):
    return [('all',np.ones(len(d),bool)),('below5',d.era5_speed<5),
            ('5_10',(d.era5_speed>=5)&(d.era5_speed<10)),
            ('10_15',(d.era5_speed>=10)&(d.era5_speed<15)),('15plus',d.era5_speed>=15)]


def limits(values,include_zero=True):
    values=np.asarray(values,float);values=values[np.isfinite(values)]
    low=float(values.min());high=float(values.max())
    if include_zero:low=min(low,0);high=max(high,0)
    padding=max((high-low)*.09,.05)
    return low-padding,high+padding


def plot_error_and_bias_case(zone,family,d,binned,statistics,cubic=False):
    plt=plotting()
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    prefix='cubic' if cubic else 'speed'
    xlabel=(r'Mean pointwise $v_f^3-v_{ERA5}^3$'+'\n'+r'(provisional (m/s)$^3$)' if cubic
            else r'Wind-speed error $v_f-v_{ERA5}$'+'\n'+'(provisional m/s)')
    biaslabel=(r'Mean cubic-resource-proxy bias'+'\n'+r'(provisional (m/s)$^3$)' if cubic
               else 'Mean wind-speed bias (provisional m/s)')
    xcolumns=[f'cube_error_{m}' if cubic else f'we_{m}' for m in MODELS]
    ycolumns=[f'pe_{m}' for m in MODELS]
    xlim=limits(np.concatenate([d[c].to_numpy() for c in xcolumns]))
    ylim=limits(np.concatenate([d[c].to_numpy() for c in ycolumns]))
    b=binned[binned.n>=30]
    bx=prefix+'_bias';by='power_bias_mw'
    xvalues=np.concatenate([b[c].to_numpy() for c in [bx,bx+'_ci025',bx+'_ci975']])
    yvalues=np.concatenate([b[c].to_numpy() for c in [by,by+'_ci025',by+'_ci975']])
    bottomx=limits(xvalues);bottomy=limits(yvalues)
    fig,axes=plt.subplots(2,3,figsize=(15,8.5))
    colors=plt.cm.viridis(np.linspace(.08,.92,len(BIN_LABELS)))
    clouds=[]
    for col,model in enumerate(MODELS):
        x=d[xcolumns[col]].to_numpy();y=d[ycolumns[col]].to_numpy()
        ax=axes[0,col]
        cloud=ax.hexbin(x,y,gridsize=48,extent=(*xlim,*ylim),mincnt=1,cmap='Greys',linewidths=0,rasterized=True)
        clouds.append(cloud)
        ax.set_xlim(*xlim);ax.set_ylim(*ylim);ax.set_title(LABELS[model]);ax.set_xlabel(xlabel);ax.set_ylabel('Hourly generation-forecast error (MW)')
        stat=statistics[(statistics.weather_model==model)&(statistics.predictor==prefix)].set_index('regime')
        ax.text(.03,.97,f'n={len(d):,}; r(all)={stat.loc["all","r"]:+.2f}\nr(5–10)={stat.loc["5_10","r"]:+.2f}; r(≥15)={stat.loc["15plus","r"]:+.2f}',
                transform=ax.transAxes,va='top',fontsize=9,bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':2})
        lower=axes[1,col]
        g=b[b.weather_model.eq(model)].set_index('wind_bin')
        for j,band in enumerate(BIN_LABELS):
            if band not in g.index:continue
            row=g.loc[band];xx=float(row[bx]);yy=float(row[by])
            for plot in [ax,lower]:
                plot.scatter(xx,yy,s=48,color=colors[j],edgecolors='white',linewidths=.7,zorder=5)
            if np.isfinite(row[bx+'_ci025']) and np.isfinite(row[by+'_ci025']):
                # Percentile limits need not bracket the point estimate, so draw endpoints directly.
                lower.hlines(yy,row[bx+'_ci025'],row[bx+'_ci975'],color=colors[j],alpha=.75,lw=1.1)
                lower.vlines(xx,row[by+'_ci025'],row[by+'_ci975'],color=colors[j],alpha=.75,lw=1.1)
        lower.set_xlim(*bottomx);lower.set_ylim(*bottomy);lower.set_xlabel(biaslabel);lower.set_ylabel('Mean generation-forecast bias (MW)')
        lower.set_title('Bias within reference-wind bands')
        for axis in [ax,lower]:
            axis.axhline(0,color='#555555',ls='--',lw=.8,zorder=2);axis.axvline(0,color='#555555',ls='--',lw=.8,zorder=2)
    maximum=max(float(c.get_array().max()) for c in clouds)
    for cloud in clouds:cloud.set_norm(LogNorm(vmin=1,vmax=max(2,maximum)))
    fig.subplots_adjust(left=.07,right=.91,top=.83,bottom=.14,hspace=.38,wspace=.27)
    cax=fig.add_axes([.935,.57,.012,.25])
    fig.colorbar(clouds[0],cax=cax,label='Forecast rows per hexagon (log scale)')
    handles=[Line2D([],[],marker='o',ls='',color=colors[j],label=f'ERA5 {label}') for j,label in enumerate(BIN_LABELS)]
    fig.legend(handles=handles,ncol=6,loc='lower center',bbox_to_anchor=(.5,.01),title='Reference mean-speed bands (provisional m/s); colored points are band means',fontsize=9,title_fontsize=10)
    metric='cubic resource proxy' if cubic else 'wind speed'
    fig.suptitle(f'{zone} | {family} generation forecasts with weather + TSO inputs | 2024–2025\n'
                 f'Signed {metric} error versus generation error: same {len(d):,} forecast rows for all three models\n'
                 'Top: hourly density and band means. Bottom: mean biases with 95% 7-day block-bootstrap intervals.',fontsize=12,y=.98)
    name=(OUT/'cubic_error_scatter'/f'cubic_weather_power_{zone}_{family}' if cubic
          else OUT/'error_bias_scatter'/f'weather_power_{zone}_{family}')
    save(fig,name);plt.close(fig)


def power_scatter_analysis():
    stats,binrows=[],[]
    for zone in ZONES:
        era=pd.read_parquet(BASE/'prepared'/f'{zone}__era5.parquet')
        weather={m:pd.read_parquet(BASE/'prepared'/f'{zone}__{m}.parquet') for m in MODELS}
        cols=[c for c in era if c.startswith('speed_p') and all(c in w for w in weather.values())]
        cube=pd.DataFrame(index=era.index)
        for model,w in weather.items():
            cube[f'cube_error_{model}']=cube_resource_error(w[cols].to_numpy(),era[cols].to_numpy())
        cube.index.name='timestamp'
        for family in FAMILIES:
            d=pd.read_parquet(HIGH/f'matched_hours__{zone}__{family}.parquet')
            n=len(d)
            d=d.merge(cube.reset_index(),on='timestamp',validate='many_to_one')
            assert len(d)==n and np.isfinite(d[[f'cube_error_{m}' for m in MODELS]].to_numpy()).all()
            d.to_parquet(OUT/'matched_data'/f'errors__{zone}__{family}.parquet',index=False)
            eligible=sorted(d.cutoff_utc.unique())
            case_stats,case_bins=[],[]
            for model in MODELS:
                for regime,mask in power_regimes(d):
                    g=d.loc[mask]
                    if not len(g):continue
                    for predictor,column in [('speed',f'we_{model}'),('cubic',f'cube_error_{model}')]:
                        x=g[column].to_numpy();y=g[f'pe_{model}'].to_numpy()
                        slope,intercept=np.polyfit(x,y,1) if len(x)>2 and np.std(x)>0 else (np.nan,np.nan)
                        row=dict(zone=zone,family=family,weather_model=model,predictor=predictor,regime=regime,n=len(g),
                            reference_points=','.join(c.split('_p')[-1] for c in cols),r=correlation(x,y),
                            slope=slope,intercept_mw=intercept,weather_error_mean=x.mean(),power_error_mean_mw=y.mean(),
                            weather_error_sd=np.std(x),power_error_sd_mw=np.std(y))
                        stats.append(row);case_stats.append(row)
                bins=pd.cut(d.era5_speed,EDGES,right=False,labels=BIN_LABELS)
                for band in BIN_LABELS:
                    g=d.loc[bins.eq(band)]
                    if not len(g):continue
                    values={'speed_bias':g[f'we_{model}'],'cubic_bias':g[f'cube_error_{model}'],'power_bias_mw':g[f'pe_{model}']}
                    row=dict(zone=zone,family=family,weather_model=model,wind_bin=band,n=len(g),
                             n_cutoffs=g.cutoff_utc.nunique(),**{name:value.mean() for name,value in values.items()})
                    ci=bootstrap_means(g,values,eligible) if len(g)>=30 else {}
                    for name in values:
                        low,high=ci.get(name,(np.nan,np.nan));row[name+'_ci025']=low;row[name+'_ci975']=high
                    binrows.append(row);case_bins.append(row)
            plot_error_and_bias_case(zone,family,d,pd.DataFrame(case_bins),pd.DataFrame(case_stats))
            if family=='timesfm3':plot_error_and_bias_case(zone,family,d,pd.DataFrame(case_bins),pd.DataFrame(case_stats),cubic=True)
            print(f'Weather-error / generation-error figures: {zone} {family}',flush=True)
    pd.DataFrame(stats).to_csv(OUT/'hourly_error_associations_speed_and_cube.csv',index=False)
    pd.DataFrame(binrows).to_csv(OUT/'reference_band_mean_biases_and_intervals.csv',index=False)


def plot_observed_generation_cube():
    """Illustrative level check: reference cubic wind proxy versus observed MW.

    The 5–10 guide is a post-hoc scale fit, not a calibrated fleet power curve.
    """
    plt=plotting()
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(2,4,figsize=(15,8))
    colors=plt.cm.viridis(np.linspace(.08,.92,len(BIN_LABELS)))
    rows=[]
    for zone,ax in zip(ZONES,axes.flat):
        d=pd.read_parquet(OUT/'matched_data'/f'errors__{zone}__timesfm3.parquet')
        era=pd.read_parquet(BASE/'prepared'/f'{zone}__era5.parquet')
        cols=[c for c in era if c.startswith('speed_p')]
        proxy=np.mean(era[cols].to_numpy(float)**3,axis=1)
        lookup=pd.Series(proxy,index=era.index)
        x=lookup.reindex(pd.DatetimeIndex(d.timestamp)).to_numpy()/1000
        y=d.actual_mw.to_numpy(float)
        peak=float(pd.read_parquet(BASE/'prepared'/f'{zone}_target.parquet').loc[lambda g:g.index.year.isin([2024,2025]),'actual_mw'].max())
        ax.hexbin(x,y,gridsize=42,mincnt=1,cmap='Greys',norm=LogNorm(),linewidths=0,rasterized=True)
        band=(d.era5_speed>=5)&(d.era5_speed<10)
        k=float(np.dot(x[band],y[band])/np.dot(x[band],x[band]))
        guide_x=np.linspace(0,float(x.max()),200)
        ax.plot(guide_x,k*guide_x,'--',color='#c25b24',lw=1.2)
        bins=pd.cut(d.era5_speed,EDGES,right=False,labels=BIN_LABELS)
        for j,label in enumerate(BIN_LABELS):
            mask=bins.eq(label)
            if mask.sum()<30:continue
            ax.scatter(x[mask].mean(),y[mask].mean(),s=48,color=colors[j],edgecolor='white',lw=.7,zorder=5)
        ax.set_xlim(0,float(x.max())*1.03);ax.set_ylim(0,peak*1.08)
        ax.set_title(zone);ax.set_xlabel(r'ERA5 mean pointwise $v^3$'+'\n'+r'(10$^3$ provisional (m/s)$^3$)')
        ax.set_ylabel('Observed offshore generation (MW)')
        rows.append(dict(zone=zone,n=len(d),points=','.join(c.split('_p')[-1] for c in cols),
            guide_fit_speed_band='5 <= ERA5 mean speed < 10',guide_mw_per_1000_cubic_units=k,
            observed_peak_mw=peak,n_guide_fit=int(band.sum()),interpretation='post-hoc illustrative scale, not fleet power-curve inference'))
    legend=axes.flat[-1];legend.axis('off')
    handles=[Line2D([],[],color='#c25b24',ls='--',label='Cubic guide scaled on 5–10 band')]
    handles += [Line2D([],[],color=colors[j],marker='o',ls='',label=f'ERA5 {label}') for j,label in enumerate(BIN_LABELS)]
    legend.legend(handles=handles,loc='center',fontsize=9,title='Point colors: reference mean-speed bands')
    fig.suptitle('Observed generation versus a cubic wind-resource proxy\nSame TimesFM3 evaluation windows; unweighted grid winds are not fleet rotor winds\nDashed guide is illustrative; actual rated speeds and fleet availability are not estimated',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.91));save(fig,OUT/'observed_generation_vs_cubic_resource');plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/'illustrative_cubic_guide_scales.csv',index=False)


def write_report():
    weather=pd.read_csv(OUT/'direct_weather_verification_metrics.csv')
    stats=pd.read_csv(OUT/'hourly_error_associations_speed_and_cube.csv')
    common=pd.read_csv(OUT/'weather_common_support.csv')
    lines=['# Direct weather skill and weather-error / generation-error figures','',
        '2024–2025, seven offshore bidding zones. All six saved generation-forecast families are retained. No inference is rerun. ERA5 is a reanalysis reference; issue times and API speed-unit metadata remain unverified.','',
        '## 1. Direct weather-model capability','',
        'The weather-only figures compare each weather model directly against ERA5, independently of the power model. Their horizontal axis is ERA5 speed and vertical axis is model speed: a value below the dashed 1:1 line is underprediction. Each panel reports RMSE, signed bias, Pearson r and prediction R²=1−SSE/SST. Higher r does not necessarily mean lower RMSE or higher forecast R².','',
        'Errors are pooled across individual grid point-hours; the plots do not average point winds before scoring. This differs deliberately from a score of regional-mean wind, which can cancel opposing spatial errors.','',
        'Overview colors use discrete, explicitly labelled nonuniform score intervals to distinguish closely grouped scores. Blue indicates better performance and red worse performance in both metrics; gray indicates unavailable coverage. Numerical scores are unchanged.','',
        'The all-model figures use identical points/hours within each zone. Sparse regional archives therefore shorten common support; missing spatial coverage is gray. The separate GFS/ICON overview uses their full shared ERA5 reference coverage, without restricting dates to regional-model availability.','',
        'Coverage matters for interpretation: PT’s all-model comparison is restricted to points 3–4, whereas its full-reference GFS/ICON comparison uses points 1–4. A ranking can change between these two questions. The 100 m series retain the existing height-normalization policy, including supplied height estimates; they are not all independently observed native 100 m winds.','',
        '| Zone | All-model shared points | Shared hours | Pooled point-hours | Models |','|---|---|---:|---:|---:|']
    for r in common.itertuples():lines.append(f'| {r.zone} | {r.points} | {r.n_hours:,} | {r.n_point_hours:,} | {r.n_models} |')
    lines+=['','![All-model weather verification](weather_skill_all_models_common_support.png)','',
        '![GFS/ICON full-reference weather verification](weather_skill_gfs_icon_full_reference.png)','',
        '## 2. Does production follow speed cubed?','',
        r'The available wind power is $P_{wind}=\tfrac12\rho A v^3$. Electrical output additionally depends on aerodynamic/control efficiency, approximately $P_{elec}=\tfrac12\rho A C_p(v)\eta(v)v^3$ while operating below rated power. Above rated speed, output is controlled; at sufficiently extreme speed turbines may shut down. The [DOE guidebook]('+SOURCE_GUIDE+') gives the wind-power equation, and the [DOE power-curve explanation]('+SOURCE_CURVE+') describes rated-speed control and severe-wind operation.','',
        r'Under a constant-coefficient, below-rated approximation, $\Delta P\propto v_f^3-v_r^3\approx3v_r^2(v_f-v_r)$. Thus a given speed error has different power implications at different baseline speeds; a single straight line through all speed regimes is not expected even under a cubic law. A 10% speed overestimate implies a 33.1% power overestimate only under those restrictive assumptions.','',
        r'The cubic proxy here is $\frac1K\sum_i(v_{f,i}^3-v_{ERA5,i}^3)$. It is neither the cube of wind-speed bias nor the cube of spatially averaged wind. The equal grid weights, missing fleet weights, changing $C_p$, capacity, availability and TSO inputs prevent interpreting this proxy as a physical generation forecast in MW.','',
        '![Observed generation versus cubic resource](observed_generation_vs_cubic_resource.png)','',
        'The figure above is a power-level check, separate from residual scatter plots. Its dashed cubic guide is scaled post-hoc on the reference 5–10 speed band and extended only for illustration; it is not a fitted turbine/fleet power curve, and the observed peak is not installed capacity. National production and unweighted grid winds need not lie on a single cubic line.','',
        '## 3. Hourly errors and actual mean biases','',
        'Each zone/family figure compares GFS, ICON-EU and ICON Global on exactly the same forecast origin, delivery hour and horizon. Generation error is the saved generation model forecast with weather **and TSO** inputs minus actual generation, in MW. It is not power output forecast by GFS itself, nor an isolated causal contribution of weather.','',
        'The cubic physical relationship concerns power levels. These scatter plots compare forecast residuals, which also depend on how the generation model uses past production, TSO forecasts and weather history. Consequently even a valid below-rated cubic power curve does not require these residuals to follow a universal cubic or straight-line relationship.','',
        '- Top row: hourly wind-speed error versus hourly generation-forecast error. Gray hexagons show density on a common scale within the figure; colored points mark reference-wind-band means.',
        '- Bottom row: true mean weather bias versus true mean generation bias, grouped by independent ERA5 wind-speed bands. Crosses are marginal 95% seven-day moving-block bootstrap intervals. Means require at least 30 forecast rows; intervals additionally require ten cutoff groups.',
        '- Cubic figures replace speed error by the grid-mean cubic-resource error. They are provided for all zones using TimesFM3; the CSV includes both predictors for all six generation families.',
        '- Correlations and fitted slopes are descriptive associations. Fleet operating regions, geography, TSO inputs and model adaptation remain confounders. Colored means can obscure within-band dispersion, so interpret both rows together.','',
        '## Figure gallery: TimesFM3 examples','']
    for zone in ZONES:
        lines += [f'### {zone}','',f'![{zone} direct weather verification](weather_calibration/weather_vs_era5_{zone}.png)','',
            f'![{zone} weather error and mean bias versus generation](error_bias_scatter/weather_power_{zone}_timesfm3.png)','',
            f'[Cubic proxy comparison](cubic_error_scatter/cubic_weather_power_{zone}_timesfm3.pdf)','',
            'Other generation families: '+', '.join(f'[{f}](error_bias_scatter/weather_power_{zone}_{f}.pdf)' for f in FAMILIES if f!='timesfm3')+'.','']
    lines+=['## Files and reproducibility','',
        '- Every figure is supplied as PNG and PDF. Figures use all matched rows; no random subsampling is used.',
        '- direct_weather_verification_metrics.csv: point-hour RMSE/bias/r/prediction-R² on clearly labelled support.',
        '- weather_common_support.csv: points, date limits and sample counts for the all-model comparison.',
        '- hourly_error_associations_speed_and_cube.csv: correlations, OLS slopes and signed means by zone/family/model/reference regime.',
        '- reference_band_mean_biases_and_intervals.csv: plotted mean biases, sample counts and seven-day block intervals.',
        '- matched_data/: saved row-level matches with the additional cubic error proxy, leaving original forecast outputs unchanged.',
        '- Reproduce with `scripts/plot_weather_skill_and_bias.py`; use `--stage weather`, `--stage power` or `--stage report` to rerun one part.']
    lines+=['','## Association summary','',
            '| Predictor | Regime | Cases | Median hourly error correlation |','|---|---|---:|---:|']
    for (predictor,regime),g in stats.groupby(['predictor','regime']):
        lines.append(f'| {predictor} | {regime} | {len(g)} | {g.r.median():+.3f} |')
    lines+=['','Cases are 7 zones × 6 generation families × 3 weather models. The summary gives cases equal weight and is descriptive, not a pooled correlation or significance test. A relationship between six band-mean points can look stronger than the underlying hourly relationship; the lower panels must not be taken as evidence of strong hour-by-hour error propagation.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    config=dict(zones=ZONES,years=[2024,2025],families=FAMILIES,weather_models=json.loads((BASE/'manifest.json').read_text()),
        reference='ERA5 reanalysis proxy',units='provisional m/s, API metadata unverified',
        weather_score_aggregation='pooled individual point-hours on identical support within each zone',
        speed_error='mean grid speed forecast minus mean grid ERA5 speed',
        cubic_error='mean over common points of forecast speed cubed minus ERA5 speed cubed',
        generation_error='generation-model forecast with weather+TSO inputs minus observed generation, MW',
        positive_error='overprediction',inference_rerun=False)
    config['illustrative_cubic_guide']='Observed MW versus mean pointwise ERA5 speed cubed; post-hoc through-origin scale fit on reference mean speed 5–10, not a fleet power-curve model'
    (OUT/'figure_methods.json').write_text(json.dumps(config,indent=2))
    print('Figure report saved:',OUT/'REPORT.md',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['all','weather','power','report'],default='all')
    args=parser.parse_args()
    for directory in ['weather_calibration','error_bias_scatter','cubic_error_scatter','matched_data']:
        (OUT/directory).mkdir(parents=True,exist_ok=True)
    if args.stage in ['all','weather']:weather_verification()
    if args.stage in ['all','power']:
        power_scatter_analysis()
        plot_observed_generation_cube()
    if args.stage in ['all','report']:write_report()


if __name__=='__main__':main()
