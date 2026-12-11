"""Polar views of saved direction-sector comparisons with signed radial labels."""
from plot_direction_power_comparisons import DEST, ORDER, COLORS, WEATHER_LABELS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def setup(ax, lower, upper):
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)
    ax.set_thetagrids(np.arange(0,360,45), ['N','NE','E','SE','S','SW','W','NW'])
    ax.set_ylim(0, upper-lower)
    ticks = np.arange(lower, upper+1, 5)
    ax.set_yticks(upper-ticks[::-1], [f'{v:+.0f}%' if v else '0%' for v in ticks[::-1]])
    ax.set_rlabel_position(22.5)
    ax.tick_params(axis='y', labelsize=8, colors='#555555')
    ax.tick_params(axis='x', labelsize=10, pad=3)
    ax.grid(alpha=.25)
    theta = np.linspace(0, 2*np.pi, 361)
    ax.plot(theta, np.full_like(theta, upper), color='#444444', lw=1.3, linestyle='--', zorder=2)


def sizes(fig, scale, y=.025):
    counts = [1000,5000,10000]
    handles = [Line2D([],[],marker='o',color='#888888',linestyle='None',
                      markersize=np.sqrt(n*scale),alpha=.7,label=f'{n:,} samples') for n in counts]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,y),ncol=3,frameon=False)


def save(fig, name):
    for ext in ['png','pdf']:
        fig.savefig(DEST/f'{name}.{ext}',dpi=190,bbox_inches='tight')
    plt.close(fig)


def main():
    data = pd.read_csv(DEST/'direction_sector_mae_changes.csv')
    data = data[data.plotted]
    plt.rcParams.update({'font.size':11,'pdf.fonttype':42})
    # Explicit positive radii avoid the 180-degree flip from negative polar radii.
    # Tick labels display the original signed MAE change, not the radial offset.
    lower = 5*np.floor(min(-5, data.power_mae_change_pct.min()-1)/5)
    upper = 10
    assert data.power_mae_change_pct.between(lower,upper).all()
    scale = 500/data.n.max()
    for family in ['timesfm3','timestral']:
        fig,axes = plt.subplots(2,4,figsize=(17,10),subplot_kw={'projection':'polar'})
        for ax,model,color in zip(axes.flat,ORDER[1:],COLORS[1:]):
            d = data[data.family.eq(family)&data.weather_model.eq(model)].sort_values('direction')
            setup(ax,lower,upper)
            ax.scatter(np.deg2rad(d.direction),upper-d.power_mae_change_pct,s=d.n*scale,
                       color=color,alpha=.8,edgecolors='white',linewidths=.6,zorder=3)
            ax.set_title(WEATHER_LABELS[model],fontsize=12,pad=20)
        fig.suptitle(f'{family}: power MAE change by wind direction, pooled bidding zones',fontsize=18,y=.98)
        fig.text(.5,.93,'Radius: MAE change vs GFS (%) · Dashed ring: 0% · Outward: larger MAE reduction',ha='center',fontsize=12)
        sizes(fig,scale)
        fig.subplots_adjust(top=.83,bottom=.12,left=.04,right=.97,wspace=.32,hspace=.48)
        save(fig,f'{family}_pooled_direction_bubbles_by_model_polar')
    d2 = data[data.weather_model.eq('icon_d2')]
    values = np.concatenate([d2.power_mae_change_pct,d2.direction_mae_change_pct])
    lower = 5*np.floor((values.min()-1)/5)
    upper = 5*np.ceil(max(5, values.max()+1)/5)
    scale = 350/d2.n.max()
    fig,axes = plt.subplots(1,2,figsize=(13,8),subplot_kw={'projection':'polar'})
    for ax,family in zip(axes,['timesfm3','timestral']):
        setup(ax,lower,upper)
        d = d2[d2.family.eq(family)].sort_values('direction')
        theta = np.deg2rad(d.direction.to_numpy())
        for metric,color,label in [('direction','#0072B2','Wind-direction MAE'),('power','#D55E00','Generation MAE')]:
            r = upper-d[f'{metric}_mae_change_pct'].to_numpy()
            ax.plot(np.r_[theta,theta[0]+2*np.pi],np.r_[r,r[0]],color=color,lw=1,alpha=.6)
            ax.scatter(theta,r,s=d.n*scale,color=color,alpha=.85,edgecolors='white',linewidths=.5,zorder=3)
        ax.set_title(family,fontsize=14,pad=25)
    fig.suptitle('ICON-D2: wind-direction and generation MAE changes on matched samples',fontsize=16,y=.98)
    fig.text(.5,.925,'Radius: MAE change vs GFS (%) · Dashed ring: 0% · Outward: larger MAE reduction',ha='center',fontsize=12)
    handles = [Line2D([],[],color=c,marker='o',label=l) for c,l in [('#0072B2','Wind-direction MAE'),('#D55E00','Generation MAE')]]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.10),ncol=2,frameon=False)
    sizes(fig,scale,.025)
    fig.subplots_adjust(top=.80,bottom=.24,left=.06,right=.94,wspace=.28)
    save(fig,'icon_d2_weather_vs_power_mae_by_direction_polar')
    (DEST/'POLAR_METHODS.md').write_text('Polar figures reuse direction_sector_mae_changes.csv without changing samples, metrics or sector selection. North is up; angle increases clockwise. Sector centres are 0,30,...330 degrees. Radius is signed MAE change displayed using an offset: r = upper bound − change, so negative changes do not flip directions. The dashed ring is 0% change; points outside it improve on GFS. Radial tick labels show the original signed percentage. Both generation-family bubble figures share radial limits and area scale. ICON-D2 panels share their own radial limits and area scale. Bubble area remains proportional to sample count. Lines in the ICON-D2 figure close at north, reflecting direction periodicity.\n')
    print('Saved three polar PNG/PDF figures:',DEST)


if __name__=='__main__':
    main()
