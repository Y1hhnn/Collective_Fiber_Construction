"""Plot paired A2 estimates from the compact tables alone."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .simulate import K, PASSES, PLATFORMS, STAGES

COLORS = {'fixed':'#ae4c24','mobile':'#007b80'}
INK = '#1b2d42'


def draw(folder, output):
    folder, output = Path(folder), Path(output)
    c = pd.read_csv(folder/'contrasts.csv').set_index(['platform','contrast'])
    t = pd.read_csv(folder/'temporal.csv')
    t = t[t['mode']=='MaskOld'].set_index(['platform','metric','stage'])
    fig,axes = plt.subplots(2,2,figsize=(12.3,7.6))
    fig.subplots_adjust(left=.09,right=.961,top=.83,bottom=.13,wspace=.26,hspace=.55)
    fig.text(.035,.937,'A2   /   How earlier deposits affect construction',weight='bold',
             fontsize=17,color=INK)
    fig.text(.035,.887,'Full observation minus masked history    ·    Lower TV error favors full observation',
             fontsize=11,color='#475b70')
    handles = [Line2D([],[],color=COLORS[p],label=p.title(),marker='o') for p in PLATFORMS]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.974,.976),ncol=2,
               frameon=False,fontsize=11)
    a,b,d,e = axes.flat
    for ax,title,unit in zip(axes.flat,
            ['a    Random joining at 30%','b    Joining controls at 12 passes',
             'c    Matched clip counts per unit of fiber','d    One observation switch on a masked route'],
            ['TV difference (pp)']*3+['TV difference per free choice (pp)']):
        ax.set_title(title,loc='left',color=INK,weight='bold',fontsize=12,pad=11)
        ax.set_ylabel(unit,color=INK,labelpad=7,fontsize=10)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=INK,pad=6,labelsize=10)
        ax.grid(axis='y',color='#e5ebf0',linewidth=.8)
        ax.set_axisbelow(True)
        ax.axhline(0,color='#758494',lw=1,ls='--')
    def plot(ax, rows, xs, p, line=True):
        y = np.array([row['mean'] for row in rows])
        err = [y-[row.lo for row in rows],[row.hi for row in rows]-y]
        ax.errorbar(xs,y,yerr=err,fmt='o-' if line else 'o',color=COLORS[p],capsize=4,
                    lw=1.7,elinewidth=1.25,ms=5.5,zorder=4)
    for p,offset in zip(PLATFORMS,[-.085,.085]):
        plot(a,[c.loc[p,f'random_{i}'] for i in PASSES],PASSES,p)
        plot(b,[c.loc[p,k] for k in ('none_12','random_12','matched_12')],
             np.arange(3)+offset,p,False)
        plot(d,[c.loc[p,f'matched_{i}'] for i in K],list(K),p)
        plot(e,[t.loc[p,'per_free',k] for k in STAGES],np.arange(3)+offset,p,False)
    for ax in (a,b,d):
        ax.set_ylim(-6.5,6.6)
        ax.set_yticks(np.arange(-6,7,2))
    a.set_xticks(PASSES)
    a.set_xlabel('Passes per robot',color=INK,labelpad=6)
    a.margins(x=.075)
    b.set_xticks(range(3),['No join','Random 30%','108 clips'])
    b.set_xlim(-.45,2.45)
    d.set_xticks(range(12,21,4),[f'{n} passes\n{k} clips' for n,k in K.items()])
    d.margins(x=.12)
    e.set_xticks(range(3),['Early\n1–4','Middle\n5–8','Late\n9–12'])
    e.set_xlim(-.45,2.45)
    e.set_ylim(-.135,.135)
    e.set_yticks([-.10,-.05,0,.05,.10])
    n = int(c.loc[('fixed','random_12'),'n'])
    fig.text(.035,.029,f'{n} paired development seeds    /    Bars show pointwise 95% confidence intervals.    '
             'Panel d uses a separate vertical scale.',fontsize=10,color='#475b70')
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=165,facecolor='white')
    plt.close(fig)
