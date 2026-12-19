"""Recreate the Phase B figure from the checked, seed-paired summaries."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .nine import PUBLISHED, check
from .study import read

from .palette import (GRID, HISTORY_COLORS, INDIGO, INK, MUTED, PALE,
                      PLATFORM_COLORS as COLORS, ZERO)


def render(root=PUBLISHED):
    val = read(root,'validation_effects').set_index('effect')
    n = int(val.loc['peer','n'])
    radial = read(root,'validation_radial').query("condition=='C3'")
    robust = read(root,'robustness').query('epsilon == .003').set_index('effect')
    subset = int(robust.loc['peer','n'])
    policies = int(robust.loc['peer','policies'])
    with plt.rc_context({'font.size':10,'axes.titleweight':'bold','axes.titlesize':12,
                         'text.color':INK,'axes.labelcolor':MUTED,'axes.titlecolor':INK,
                         'xtick.color':MUTED,'ytick.color':INK,'axes.edgecolor':GRID,
                         'axes.spines.right':False,'axes.spines.top':False,
                         'axes.spines.left':False,'ytick.major.size':0}):
        fig = plt.figure(figsize=(12,7.6))
        gs = fig.add_gridspec(2,2,left=.135,right=.955,bottom=.136,top=.84,
                              wspace=.36,hspace=.57,width_ratios=[1.12,1],height_ratios=[1,1.26])
        a,b,c = (fig.add_subplot(where) for where in (gs[0,0],gs[0,1],gs[1,:]))
        fig.text(.03,.943,'Material history and radial response',fontsize=19,weight='bold')
        fig.text(.03,.9,f'Phase B   /   {n} paired validation seeds   /   Six known targets   /   Shared R17J06',color=MUTED,fontsize=11)
        fig.legend([plt.Line2D([],[],marker=m,color=col,lw=1.6) for col,m in zip(COLORS.values(),['o','s'])],
                   ['Fixed','Mobile'],ncol=2,frameon=False,loc='upper right',bbox_to_anchor=(.97,.966))
        a.set_title('A    Reduction in distribution error',loc='left',pad=12)
        a.axvline(0,lw=1,color=MUTED)
        for (plat,color),off,m in zip(COLORS.items(),[.14,-.14],['o','s']):
            for i,e in enumerate(['self','peer','join_none','join_random']):
                x = val.loc[plat+'_'+e]
                a.plot([x.lo,x.hi],[3-i+off]*2,color=color,lw=2)
                a.plot(x['mean'],3-i+off,m,color=color,ms=5)
            d = radial[radial.platform==plat].sort_values('goal')
            b.plot(d.goal,d.m,marker=m,color=color,lw=1.7,ms=6)
            for j,row in enumerate(d.itertuples()):
                b.annotate(f'{row.m:.3f}',(row.goal,row.m),xytext=(9,-8 if j==0 else 0),textcoords='offset points',
                           ha='left',va='center',color=color,weight='bold')
        a.set_yticks(range(4),['C2 − C3','C1 − C3','Peer   B3 − C3','Self   A3 − B3'])
        a.set_ylim(-.55,3.55)
        a.set_xlim(-.004,.045)
        a.set_xlabel(r'Paired gain in $SW_1/R$  (95% CI)')
        b.set_title('B    Released midsection radius under C3',loc='left',pad=12)
        b.plot([.6,.75],[.6,.75],ls='--',color=MUTED,lw=1.2,zorder=0)
        b.text(.68,.63,'Target',color=MUTED)
        b.set_xticks([.60,.75],[r'$0.60R$',r'$0.75R$'])
        b.set_xlim(.58,.802)
        b.set_ylim(.555,.94)
        b.set_yticks([.6,.7,.8,.9])
        b.set_xlabel('Target mean radius')
        b.set_ylabel('Released mean / R')
        c.set_title(f'C    Sensitivity across {policies} policies within 0.003 of the minimum calibration loss',loc='left',pad=15)
        keys = ['self','mobile_peer','fixed_peer','peer_radial','peer_helix','peer_turns']
        labels = ['Self, pooled','Peer, Mobile','Peer, Fixed','Peer, 0.75 − 0.60','Peer, helices − U','Peer, two − one']
        c.axvline(0,lw=1,color=MUTED)
        rng = read(root,'near_effects')
        c.text(1,1.014,'Positive',transform=c.transAxes,ha='right',color=MUTED,fontsize=9)
        for i,k in enumerate(keys):
            y = len(keys)-1-i
            x = robust.loc[k]
            values = rng[rng.effect==k].sort_values('code')['mean']
            c.hlines(y,x.minimum,x.maximum,color=PALE,lw=2)
            c.scatter(values,y+np.sin(np.arange(len(values))*2.4)*.142,color=INDIGO,
                      s=9,alpha=.5,linewidths=0)
            c.text(1,y,f'{int(x.positive)} / {policies}',ha='right',va='center',
                   transform=c.get_yaxis_transform(),weight='bold')
        c.set_yticks(range(len(keys)),labels[::-1])
        c.set_ylim(-.53,len(keys)-.47)
        c.set_xlim(min(-.012,robust.loc[keys].minimum.min()-.002),robust.loc[keys].maximum.max()+.008)
        c.set_xlabel(r'Mean gain or difference in gains  ($SW_1/R$)')
        for ax in (a,b,c):
            ax.grid(axis='y' if ax is b else 'x',color=GRID,alpha=.65,lw=.8)
            ax.set_axisbelow(True)
        fig.text(.03,.032,f'Panel C uses the first {subset} validation seeds. Each dot is one policy mean. U denotes the uniform pattern.',
                 color=MUTED,fontsize=10)
        fig.savefig(root/'Phase-B.png',dpi=180,facecolor='white')
        plt.close(fig)


def joining(root=PUBLISHED,*,batch_name="development"):
    """Study II. Keep absolute accuracy and history gains in separate panels."""
    by_arm = read(root,'probability')
    paired = read(root,'history_probability').query("contrast=='peer'")
    n = int(paired.n.iloc[0])
    inks = HISTORY_COLORS
    with plt.rc_context({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':GRID,'text.color':INK,'axes.labelcolor':MUTED,
                         'xtick.color':MUTED,'ytick.color':MUTED}):
        fig,axes = plt.subplots(2,2,figsize=(11,7.6),sharex=True,sharey='row')
        fig.subplots_adjust(left=.105,right=.97,top=.795,bottom=.145,hspace=.19,wspace=.1)
        fig.text(.04,.94,'How joining probability changes the value of peer history',
                 fontsize=17,weight='bold')
        fig.text(.04,.89,f'Study II   /   {n:,} {batch_name} seeds   /   Six targets   /   R17J06 routing',
                 color=MUTED)
        for j,platform in enumerate(['fixed','mobile']):
            top,bottom = axes[:,j]
            top.set_title(platform.title(),loc='left',weight='bold',color=INK,pad=10)
            for ax in [top,bottom]:
                ax.grid(axis='y',color=GRID,lw=.8)
                ax.set_axisbelow(True)
                ax.axvline(30,color=ZERO,ls=':',lw=1.3)
                ax.set_xlim(-2,102)
                ax.set_xticks(range(0,101,10))
            for (arm,color),label,marker in zip(inks.items(),['Target only','Self history','Full history'],
                                               ['^','s','o']):
                d = by_arm[(by_arm.platform==platform)&(by_arm.arm==arm)].sort_values('percent')
                top.plot(d.percent,d.sw,marker=marker,color=color,lw=1.8,ms=4,label=label)
            x = paired[paired.platform==platform].sort_values('percent')
            bottom.axhline(0,color=MUTED,lw=1)
            bottom.fill_between(x.percent,x.lo,x.hi,color=COLORS[platform],alpha=.20,linewidth=0)
            bottom.plot(x.percent,x['mean'],color=COLORS[platform],lw=2,marker='o',ms=4)
            bottom.set_xlabel('Random joining probability (%)')
        axes[0,0].set_ylabel(r'Mean $SW_1/R$   (lower is better)')
        axes[1,0].set_ylabel('Peer gain   (B − C)')
        axes[0,0].legend(loc='upper left',frameon=False)
        axes[0,0].set_ylim(.078,.223)
        axes[1,0].set_ylim(-.012,.054)
        fig.text(.04,.045,'Dotted lines mark the 30% control. Shading shows pointwise paired 95% intervals. Positive gains favor full history.',
                 color=MUTED,fontsize=9.5)
        fig.savefig(root/'Joining.png',dpi=180,facecolor='white')
        plt.close(fig)


if __name__=='__main__':
    check(require_dev=True)
    render()
    joining()
