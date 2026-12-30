"""Generate publication figures from aggregate revised results."""
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
O=Path(__file__).resolve().parent.parent/'results'
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':7,'axes.labelsize':7.2,'axes.titlesize':8.0,'xtick.labelsize':6.8,'ytick.labelsize':7,'legend.fontsize':6.7})
fig,ax=plt.subplots(figsize=(3.4,1.95));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
def box(x,y,w,h,txt,fs=6.5):
    p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.017',facecolor='#f4f4f4',edgecolor='#444444',linewidth=.8);ax.add_patch(p);ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs)
def arrow(x1,y1,x2,y2):
    ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='-|>',lw=.75,color='#343434',shrinkA=0,shrinkB=0,mutation_scale=8))
box(.10,.82,.80,.13,'Scores + static follower graph')
box(.10,.62,.80,.13,'Deduplicate; chronological split')
box(.10,.42,.80,.13,'Fit thresholds; direct / exact 2-hop')
arrow(.5,.82,.5,.75);arrow(.5,.62,.5,.55)
box(.015,.16,.30,.18,'Avalanches\nNull tests',6.1)
box(.35,.16,.30,.18,'Tail fitting\nSOC tests',6.1)
box(.685,.16,.30,.18,'Forecasts\nFit / validate / test',5.7)
arrow(.5,.42,.5,.39);ax.plot([.165,.835],[.39,.39],color='#343434',lw=.75)
for x in [.165,.5,.835]:arrow(x,.39,x,.34)
ax.text(.5,.045,'Separate clustering, criticality and predictive utility',ha='center',fontsize=6.6,fontstyle='italic')
fig.savefig(O/'framework.png',dpi=400,bbox_inches='tight',pad_inches=.02);plt.close(fig)
p=pd.read_csv(O/'permutation_4999.csv');names=['Delhi','Club','Elections','Sports','Verdict'];x=np.arange(len(names))
fig,axs=plt.subplots(2,1,figsize=(3.4,2.65),sharex=True,layout='constrained')
for j,ax in enumerate(axs,1):
 d=p[(p.hop==j)&(p['null']=='degree')].set_index('dataset').loc[names];mean=d.null_mean.to_numpy()
 ax.errorbar(x-.08,mean,yerr=np.vstack([mean-d.null_q025,d.null_q975-mean]),fmt='o',ms=3,color='#414141',capsize=2,lw=.8,label='Degree null (95% range)')
 ax.scatter(x+.08,d.observed,c='#982f25',marker='D',s=15,label='Observed',zorder=4)
 ax.set_ylabel('Mean size');ax.grid(axis='y',alpha=.24,lw=.6);ax.set_title('(a) Direct links' if j==1 else '(b) Direct + exact two-hop',loc='left',fontweight='bold');ax.spines[['top','right']].set_visible(False)
 if j==1:ax.legend(frameon=False,loc='upper right')
axs[-1].set_xticks(x,names)
fig.savefig(O/'permutation_comparison.png',dpi=350,bbox_inches='tight',pad_inches=.02);plt.close(fig)
