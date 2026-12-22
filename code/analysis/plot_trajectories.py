import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--analysis-dir',type=Path,default=Path('DG10_2_analysis'));a=p.parse_args().analysis_dir
s=pd.read_csv(a/'scalar_trajectories.csv');s=s[(s.rgkmax==10)&(s.loop<=10)&~s.transition.str.contains('U')]
fig,axes=plt.subplots(1,2,figsize=(10.5,4.1),sharex=True,layout='constrained')
styles={'F→S':('o','-'),'F→F':('s','--'),'S→S':('^','-.'),'S→F':('D',':')}
for ax,name,ylabel in zip(axes,['potential_rms','energy_change_ha'],['RMS potential change','Absolute energy change']):
    w=s.pivot(index=['material_id','kdist','transition','loop'],columns='eta',values=name).reset_index(); assert (w[[1.,1.4]]>0).all().all();w['ratio']=np.log10(w[1.4]/w[1.]);
    for tr,(marker,ls) in styles.items():
        g=w[w.transition==tr].groupby('loop').ratio; v=g.median(); n=g.count(); assert len(set(n))==1; ax.plot(v.index,v.values,marker=marker,ls=ls,ms=4,lw=1.6,label=f'{tr} (n={n.iloc[0]})')
    ax.axhline(0,color='0.5',lw=.8);ax.set_xlabel('SCF loop');ax.set_title(ylabel,loc='left',fontsize=11);ax.set_xticks([2,4,6,8,10]);ax.grid(axis='y',alpha=.18); ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel(r'Median $\log_{10}(X_{\eta=1.4}/X_{\eta=1.0})$');axes[1].legend(frameon=False,loc='lower left',fontsize=9);fig.suptitle('Matched RGKMAX = 10 configurations | both outcomes resolved',fontsize=12,fontweight='semibold')
fig.savefig(a/'SCF_trajectory_contrasts.png',dpi=300,bbox_inches='tight');fig.savefig(a/'SCF_trajectory_contrasts.svg',bbox_inches='tight')
