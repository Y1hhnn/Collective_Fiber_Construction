"""Rebuild the three-study panels from the audited paired scores and summaries."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .phase_c import PUBLISHED, check
from .study import read
from .nine_figures import joining
from .palette import (BERRY, GRID, HISTORY_COLORS, INDIGO, INK, MUTED, PALE,
                      PLATFORM_COLORS as COLORS, RADIUS_COLORS, SLATE, WASH)

STYLE = {'font.size':10,'text.color':INK,'axes.labelcolor':MUTED,
         'axes.titlecolor':INK,'axes.titleweight':'bold','axes.titlesize':11,
         'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
         'axes.edgecolor':GRID,'xtick.color':MUTED,'ytick.color':INK,
         'ytick.major.size':0,'legend.frameon':False,'savefig.facecolor':'white'}
SERIES = {'fixed':(COLORS['fixed'],'o',.22),'mobile':(COLORS['mobile'],'s',-.22),
          'pooled':(INK,'D',0)}


def title(fig,heading,description):
    fig.text(.034,.931,heading,size=17,weight='bold')
    fig.text(.034,.878,description,size=10.5,color=MUTED)


def finish(fig,root,name,caption):
    fig.text(.034,.038,caption,color=MUTED,size=9.4)
    fig.savefig(root/(name+'.png'),dpi=180)
    plt.close(fig)


def vertical(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='x',lw=.7,color=GRID,alpha=.75)
    ax.axvline(0,color=MUTED,lw=1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
    ax.margins(x=.08)


def forest(ax,frame,items,subtitle):
    frame = frame[frame.metric=='sw'].set_index(['contrast','platform'])
    y = np.arange(len(items))[::-1]
    for loc,code in zip(y,items):
        if loc%2==1:
            ax.axhspan(loc-.47,loc+.47,color=WASH,zorder=-3)
        for platform,(col,marker,offset) in SERIES.items():
            x = frame.loc[(code,platform)]
            ax.plot([1000*x.lo,1000*x.hi],[loc+offset]*2,c=col,lw=1.7)
            ax.plot(1000*x['mean'],loc+offset,marker,c=col,ms=4.5)
    ax.set_ylim(-.5,len(items)-.5)
    ax.set_yticks(y,list(items.values()))
    ax.set_title(subtitle,loc='left',pad=12)
    ax.set_xlabel(r'Error reduction   ($10^{-3}$)')
    vertical(ax)


def study_effects(root,n):
    fig,(a,b) = plt.subplots(1,2,figsize=(12.5,6.65))
    fig.subplots_adjust(left=.16,right=.97,top=.751,bottom=.155,wspace=.61)
    title(fig,'What changes the released shape?',
          f'{n:,} paired test seeds   /   Six targets   /   Positive values indicate lower distribution error')
    fig.legend([Line2D([],[],color=c,marker=m,lw=1.5,ms=5) for c,m,d in SERIES.values()],
               ['Fixed','Mobile','Pooled'],ncol=3,loc='upper right',bbox_to_anchor=(.98,.974))
    primary = read(root,'history')
    extra = read(root,'auxiliary')
    joined = read(root,'joining')
    forest(a,pd.concat([primary,extra,joined]),
           {'self':'Self history','peer':'Peer history','routing':'Peer input to RR',
            'joining':'Peer input to RJ','C1-C2':'Random 30% vs none',
            'join_random':'RJ vs random 30%','join_count':'RJ vs RandomK','join_fixed':'RJ vs BestFixed'},
           'A    Material history and physical joining')
    forest(b,pd.concat([read(root,'prediction'),extra]),
           {'PR':'PR vs C3','PJ':'PJ vs C3','combined':'PR + PJ vs C3',
            'PR_random':'PR vs random turns','PJ_random':'PJ vs RandomK',
            'PJ_fixed':'PJ vs BestFixed','increment_PJ':'Adding PJ to PR','synergy':'Interaction'},
           'B    Prediction and matched controls')
    finish(fig,root,'Effects','Intervals are pointwise 95% paired intervals. The two panels use different scales. Interaction is the combined gain minus the two individual gains.')


def target_effects(root,n):
    data = read(root,'cross_study').query("metric=='sw'")
    data = data[(data.role=='primary')|((data.section=='A')&(data.platform=='mobile-fixed'))]
    data = data.set_index(['factor','contrast'])
    names = ['Self history','Peer history','Physical joining','Reactive joining','PR','PJ','PR + PJ']
    mechanisms = ['self','peer','physical','reactive','PR','PJ','combined']
    factors = {'helices-uniform':'Helices − uniform','two-single':'Two − one turn',
               'large-small':'0.75R − 0.60R','all':'Mobile − Fixed'}
    fig,axes = plt.subplots(1,4,figsize=(13,6.4),sharey=True)
    fig.subplots_adjust(left=.145,right=.973,top=.753,bottom=.17,wspace=.22)
    title(fig,'Where do the gains change?',
          f'{n:,} paired test seeds   /   Difference in gains × 1,000   /   Positive values favor the first level in each heading')
    for ax,(factor,label) in zip(axes,factors.items()):
        for i,key in enumerate(mechanisms):
            if i in (2,3):
                ax.axhspan(5.5-i,6.5-i,color=WASH,zorder=-3)
            x = data.loc[(factor,key)]
            col = SLATE if factor=='all' else INDIGO
            solid = factor=='all' or x.p_holm<.05
            ax.plot([1000*x.lo,1000*x.hi],[6-i]*2,color=col,lw=1.6)
            ax.plot(1000*x['mean'],6-i,'o' if factor!='all' else 's',ms=5.5,
                    mec=col,mfc=col if solid else 'white',mew=1.4)
        vertical(ax)
        ax.set_title(label,pad=13)
        ax.set_yticks(range(7),names[::-1])
        ax.set_ylim(-.6,6.6)
        ax.tick_params(axis='x',labelsize=9)
        ax.set_xlabel('Secondary' if factor=='all' else 'Primary')
    finish(fig,root,'Moderators','Filled indigo circles pass Holm correction across 21 primary contrasts. Intervals are pointwise 95% intervals. Gray squares show platform differences.')


def sections(root,n):
    profiles = read(root,'radial')
    fig,axes = plt.subplots(2,2,figsize=(10.8,7.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.965,top=.787,bottom=.147,wspace=.14,hspace=.26)
    title(fig,'Released radius along the cylinder',
          f'Study I   /   {n:,} test seeds   /   Mean across uniform, one-turn and two-turn targets')
    for j,platform in enumerate(COLORS):
        for i,(goal,keys) in enumerate([(.60,['T1','T2','T3']),(.75,['T4','T5','T6'])]):
            ax = axes[i,j]
            data = profiles[(profiles.platform==platform)&profiles.target.isin(keys)]
            for code,c in [(arm+'3', col) for arm, col in HISTORY_COLORS.items()]:
                sub = data[data.condition==code].groupby('h')[['m','expected_m']].mean()
                ax.plot(sub.index,sub.m,lw=1.9,color=c,label=code)
            ax.plot(sub.index,sub.expected_m,lw=1.7,ls='--',color=INK,label='Target')
            ax.set_title(f'{platform.title()}    /    {goal:.2f}R',loc='left',pad=8)
            ax.grid(axis='y',color=GRID,alpha=.7)
            ax.set_xlim(0,1)
            if i:
                ax.set_xlabel('Normalized height')
            if j==0:
                ax.set_ylabel('Mean radius / R')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',
               bbox_to_anchor=(.98,.965),ncol=4)
    finish(fig,root,'Radius','Curves use the 24 scoring sections. Midplane diagnostics in the report are evaluated directly at height 0.5.')


def prediction_by_radius(root,n):
    df = read(root,'cross_study').query("metric=='sw' and section=='D'")
    df = df.set_index(['platform','factor','contrast'])
    fig,axes = plt.subplots(1,2,figsize=(11.8,5.6),sharey=True,sharex=True)
    fig.subplots_adjust(left=.116,right=.97,top=.718,bottom=.205,wspace=.13)
    title(fig,'Prediction gains depend on platform and target radius',
          f'{n:,} paired seeds   /   Three patterns per radius   /   Positive values indicate lower error than C3')
    levels = [('small','0.60R',RADIUS_COLORS['small'],'o'),('large','0.75R',RADIUS_COLORS['large'],'s')]
    for ax,platform in zip(axes,['fixed','mobile']):
        for i,key in enumerate(['PR','PJ','combined']):
            if i==1:
                ax.axhspan(.5,1.5,color=WASH,zorder=-3)
            for offset,(goal,_,color,marker) in zip([.18,-.18],levels):
                est = df.loc[(platform,goal,key)]
                y = 2-i+offset
                x,lo,hi = (1000*est[field] for field in ['mean','lo','hi'])
                ax.plot([0,x],[y,y],lw=1.2,color=color,alpha=.45)
                ax.plot([lo,hi],[y,y],lw=2.4,color=color)
                ax.plot(x,y,marker,c=color,ms=6)
                label = f'{x:+.2f}' if abs(x)>=.005 else '≈ 0'
                ax.text(max(hi+.38,.22) if x>-1.2 else hi+.38,y,label,color=color,
                        va='center',fontsize=9.5,weight='bold',
                        bbox=dict(fc=WASH if i==1 else 'white',ec='none',pad=.45))
        ax.set_title(platform.title(),loc='left',pad=12)
        ax.set_yticks([0,1,2],['PR + PJ','PJ','PR'])
        ax.set_ylim(-.5,2.5)
        ax.set_xlabel(r'Error reduction vs C3   ($10^{-3}$)')
        vertical(ax)
        ax.set_xlim(-3.7,13.2)
        ax.set_xticks([-3,0,3,6,9,12])
    fig.legend([Line2D([],[],color=c,marker=m) for _,_,c,m in levels],
               [label for _,label,_,_ in levels],ncol=2,loc='upper right',bbox_to_anchor=(.98,.896))
    finish(fig,root,'Prediction-Radius','Exploratory breakdown. Dark whiskers show pointwise paired 95% intervals. PR changes routing. PJ changes joining.')


def realization(root,n):
    """Keep radial bias and signed pattern response distinct from distribution error."""
    cells = read(root,'cells').set_index(['platform','target','condition'])
    response = read(root,'response').set_index(['platform','target','condition'])
    fig,axes = plt.subplots(1,3,figsize=(12.2,5.8),sharey=True)
    fig.subplots_adjust(left=.166,right=.963,top=.715,bottom=.205,wspace=.24)
    title(fig,'Which parts of the target survive release?',
          f'{n:,} paired test seeds   /   Point estimates   /   The requested helical amplitude is 0.04R')
    rows = [('fixed',.60),('fixed',.75),('mobile',.60),('mobile',.75)]
    series = {'C3':(INK,'o',.15),'PR+PJ':(INDIGO,'s',-.15)}
    for i,(platform,goal) in enumerate(rows):
        keys = ['T1','T2','T3'] if goal==.60 else ['T4','T5','T6']
        for code,(color,marker,offset) in series.items():
            bias = np.mean([cells.loc[(platform,k,code),'m'] for k in keys])-goal
            ratios = [response.loc[(platform,k,code),'a'+str(j)]/.04 for j,k in enumerate(keys[1:],1)]
            for ax,x in zip(axes,[bias,*ratios]):
                ax.plot([0,x],[3-i+offset]*2,color=color,lw=1.5)
                ax.plot(x,3-i+offset,marker,c=color,ms=6)
    for j,(ax,label) in enumerate(zip(axes,['A    Midplane radius','B    One turn','C    Two turns'])):
        ax.axhspan(-.5,1.5,color=WASH,zorder=-3)
        ax.set_title(label,loc='left',pad=12)
        ax.axhline(1.5,color=GRID,lw=1)
        ax.set_yticks(range(4),[f'{b.title()}    {g:.2f}R' for b,g in rows[::-1]])
        ax.set_ylim(-.5,3.5)
        vertical(ax)
        if j:
            ax.axvline(1,color=MUTED,linestyle='--',lw=1)
            ax.set_xlim(min(-.08,ax.get_xlim()[0]),max(1.04,ax.get_xlim()[1]))
            ax.set_xticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%'])
        ax.set_xlabel('Mean bias / R' if not j else 'Signed amplitude / target')
    fig.legend([Line2D([],[],color=c,marker=m) for c,m,d in series.values()],
               list(series),ncol=2,loc='upper right',bbox_to_anchor=(.98,.973))
    finish(fig,root,'Response','A averages the three patterns. Positive bias means insufficient contraction. B and C project each released shape onto its requested helix.')


def prediction(root,n):
    th = read(root,'thresholds')
    perf = read(root,'performance')
    actions = read(root,'actions')
    fig,axes = plt.subplots(1,3,figsize=(13,5.75),gridspec_kw={'width_ratios':[1,1,1.35]})
    fig.subplots_adjust(left=.078,right=.975,top=.716,bottom=.218,wspace=.47)
    title(fig,'How often does prediction intervene?',
          f'Study III   /   Thresholds chosen on 128 separate seeds   /   Deployment evaluated on {n:,} test seeds')
    for ax,kind,letter in zip(axes[:2],('PR','PJ'),'AB'):
        sub = th[th.kind==kind].sort_values('quantile')
        idx = np.arange(len(sub))
        chosen = sub[sub.changes>0].sort_values(['sw','index']).iloc[0]
        ax.bar(idx,100*sub.rate,color=[BERRY if v==chosen['index'] else PALE for v in idx],width=.63)
        ax.set_xticks(idx,[f'{q*100:g}' for q in sub['quantile']],rotation=30,ha='right')
        ax.set_yscale('log')
        ax.set_ylim(.01,150)
        ax.set_yticks([.01,.1,1,10,100],['0.01','0.1','1','10','100'])
        ax.set_ylabel('Actions changed (%)')
        ax.set_xlabel('Threshold percentile')
        ax.set_title(f'{letter}    {kind} selection',loc='left',pad=12)
        ax.grid(axis='y',color=GRID,alpha=.7)
        ax.set_axisbelow(True)
    ax = axes[2]
    labels = ['C3','PR','PJ','PR+PJ']
    for platform,col in COLORS.items():
        table = perf[perf.platform==platform].set_index('condition').loc[labels]
        ax.plot(range(4),table.sw,'o-',label=platform.title(),color=col,lw=1.8)
    ax.set_xticks(range(4),labels)
    ax.set_title('C    Test error by strategy',loc='left',pad=12)
    ax.set_ylabel(r'Mean $SW_1/R$')
    ax.legend(loc='best',fontsize=9)
    ax.grid(axis='y',color=GRID,alpha=.8)
    x = actions[actions.platform=='pooled'].set_index('condition')
    finish(fig,root,'Prediction',f'Red bars mark the selected thresholds. On the test panel PR changed {100*x.loc["PR","rr_rate"]:.2f}% of free routing actions and PJ changed {100*x.loc["PJ","rj_rate"]:.2f}% of crossings.')


def render(root=PUBLISHED):
    cfg = json.loads((root/'plan.json').read_text())
    lo,hi = cfg['blocks']['test']
    with plt.rc_context(STYLE):
        for draw in (study_effects,target_effects,sections,realization,prediction,prediction_by_radius):
            draw(root,hi-lo+1)
    joining(root,batch_name='test')


if __name__=='__main__':
    check()
    render()
