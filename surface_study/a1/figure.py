"""A1 paired effects and depth profile, plotted from the saved results only."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from .model import PLATFORMS, targets


def draw(dest):
    table = pd.read_csv(dest/'contrasts.csv')
    with np.load(dest/'runs.npz') as a:
        mass, platform, cond = a['shares'], a['platform'], a['condition']
    ink,muted,grid = '#1b2d42','#495e70','#dce3e9'
    colors = {'fixed':'#b55623','mobile':'#007e85'}
    plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','text.color':ink,
                         'axes.labelcolor':ink,'xtick.color':muted,'ytick.color':muted,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                         'axes.edgecolor':grid,'axes.titleweight':'bold','axes.titlelocation':'left'})
    fig,(left,right) = plt.subplots(1,2,figsize=(12.8,5.25))
    fig.subplots_adjust(left=.135,right=.975,wspace=.30,top=.75,bottom=.235)
    fig.text(.031,.925,'A1   /   Material history and released fiber distribution',fontsize=17,weight='bold')
    legend=[Line2D([],[],marker='o',linestyle='None',color=c,markersize=8,label=p.title())
            for p,c in colors.items()]
    legend.append(Line2D([],[],color=ink,ls='--',label='Target'))
    fig.legend(handles=legend,bbox_to_anchor=(.98,.973),loc='upper right',ncol=3,frameon=False,
               columnspacing=1.25,handletextpad=.35)
    left.set_title('a    Effect of reading earlier material',pad=16,fontsize=13)
    left.set_axisbelow(True)
    left.axvline(0,color=muted,lw=1.0)
    left.grid(axis='x',color=grid,lw=.7)
    for i,contrast in enumerate(['B_nojoin - A_nojoin','B - A']):
        for p,offset in zip(PLATFORMS,(.15,-.15)):
            row=table[(table.platform==p)&(table.metric=='tv')&(table.comparison==contrast)].iloc[0]
            x=row['mean']
            y=1-i+offset
            left.errorbar(x,y,xerr=[[x-row.lo],[row.hi-x]],fmt='o',ms=7,lw=1.8,capsize=4,
                          color=colors[p])
            left.text(x,y+.103,f'{x:+.2f}',color=colors[p],ha='center',va='bottom',weight='bold',fontsize=10)
    left.set(yticks=[0,1],yticklabels=['Random 30%','No joins'],ylim=(-.47,1.55),
             xlim=(-5.2,4.5),xticks=[-4,-2,0,2,4],xlabel='TV difference, M − MaskOld (percentage points)')
    right.set_title('b    Inner material share after release',pad=16,fontsize=13)
    right.grid(axis='y',color=grid,lw=.7)
    right.set_axisbelow(True)
    x=np.arange(1,5)
    for p,offset in zip(PLATFORMS,(-.15,.15)):
        # Each height band contains exactly one quarter of total material.
        shares=400*mass[(platform==p)&(cond=='C'),:,0].sum(axis=2).mean(axis=1)
        right.bar(x+offset,shares.mean(axis=0),width=.28,color=colors[p])
    right.plot(x,400*targets()[0,0].sum(axis=0),'o--',color=ink,ms=5,lw=1.6)
    right.set(xlim=(.52,4.48),xticks=x,xticklabels=['Bottom','Lower mid','Upper mid','Top'],
              ylim=(0,80),yticks=[0,20,40,60,80],xlabel='Height band  ·  RR + RJ, all three designs',
              ylabel='Share within band (%)')
    for ax in (left,right):
        ax.tick_params(length=0,pad=7)
        ax.xaxis.labelpad=10
    fig.text(.031,.051,'4 robots  /  12 passes each  /  500 paired seeds',fontsize=10,color=muted)
    fig.text(.974,.051,'Panel a shows paired 95% intervals. A negative difference favors M.',ha='right',fontsize=10,color=muted)
    fig.savefig(dest/'A1-Baselines.png',dpi=180,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest',type=Path)
    draw(parser.parse_args().dest)
