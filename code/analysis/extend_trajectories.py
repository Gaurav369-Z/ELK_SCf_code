"""Analyze fixed-window and available-pair SCF trajectories. No ELK execution or model fitting."""
import argparse, pathlib, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
ap=argparse.ArgumentParser(); ap.add_argument('--input-dir',type=pathlib.Path,default=pathlib.Path('reextracted')); ap.add_argument('--output-dir',type=pathlib.Path,default=pathlib.Path('.')); a=ap.parse_args(); O=a.output_dir; O.mkdir(parents=True,exist_ok=True)
p=pd.read_csv(a.input_dir/'matched_pairs.csv'); t=pd.read_csv(a.input_dir/'scalar_trajectories.csv'); assert len(p)==336 and len(t)==38581 and not t.duplicated(['point_id','loop']).any()
assert (t[['potential_rms','energy_change_ha']]>0).all().all() and np.isfinite(t[['potential_rms','energy_change_ha']]).all().all()
p['pair_id']=p.low_id
meta=['pair_id','material_id','chemical_system','cohort','rgkmax','kdist','transition']
low=t.merge(p[['low_id','pair_id']],left_on='point_id',right_on='low_id',validate='many_to_one'); high=t.merge(p[['high_id','pair_id']],left_on='point_id',right_on='high_id',validate='many_to_one')
cols=['pair_id','loop','potential_rms','energy_change_ha']; z=low[cols].merge(high[cols],on=['pair_id','loop'],suffixes=('_low','_high'),validate='one_to_one').merge(p[meta],on='pair_id',validate='many_to_one')
for d in ['potential_rms','energy_change_ha']:z[d+'_ratio']=np.log10(z[d+'_high'])-np.log10(z[d+'_low'])
metrics=['potential_rms_ratio','energy_change_ha_ratio']; resolved={'F→S','F→F','S→S','S→F'}
win=z[z.loop.between(2,10)]; eligible=set(win.groupby('pair_id').size().loc[lambda x:x==9].index); p['complete_2_10']=p.pair_id.isin(eligible)
assert p[(p.rgkmax==10)&p.transition.isin(resolved)].complete_2_10.all()
assert p[p.rgkmax==6].complete_2_10.all()
# Per-pair mean log ratio over entire fixed window; not a ratio of arithmetic means.
w=win[win.pair_id.isin(eligible)].groupby('pair_id')[metrics].mean().reset_index().merge(p[meta],on='pair_id',validate='one_to_one')
w.to_csv(O/'fixed_window_pairs.csv',index=False); z[z.loop<=20].to_csv(O/'paired_diagnostics_loops_2_20.csv',index=False)
# Summaries: separate all outcomes and resolved only, and transition-specific cohorts.
def groups(frame):
 for R in (6,10):
  for c in ['all','development','independent']:
   g=frame[frame.rgkmax.eq(R) & (True if c=='all' else frame.cohort.eq(c))]
   for tr in ['all','resolved','F→S','S→S','F→F','S→F','F→U','U→S','U→U']:
    gg=g if tr=='all' else g[g.transition.isin(resolved)] if tr=='resolved' else g[g.transition.eq(tr)]
    if len(gg):yield R,c,tr,gg

def descriptive(v):
 v=np.asarray(v,float); n=len(v)
 return dict(n=n,median=float(np.median(v)) if n else np.nan,q25=float(np.quantile(v,.25)) if n else np.nan,q75=float(np.quantile(v,.75)) if n else np.nan,lower=int((v<0).sum()),higher=int((v>0).sum()),equal=int((v==0).sum()))
rows=[]
for R,c,tr,g in groups(p):
 for loop in range(2,21):
  a=z[z.loop.eq(loop)&z.pair_id.isin(g.pair_id)]
  for d in metrics:rows.append(dict(rgkmax=R,cohort=c,transition=tr,loop=loop,metric=d,total_pairs=len(g),**descriptive(a[d])))
s=pd.DataFrame(rows); s.to_csv(O/'iteration_summary.csv',index=False)
# Exploratory percentile cluster bootstrap of fixed-window pair-level median, sampling whole chemical systems.
# Pooled groups can share chemicals across prototypes but development and independent are disjoint.
rng=np.random.default_rng(20261220); B=4000
out=[]
for R,c,tr,g in groups(w):
 for d in metrics:
  rec=dict(rgkmax=R,cohort=c,transition=tr,metric=d,chemical_systems=g.chemical_system.nunique(),**descriptive(g[d]))
  rec.update(ci_low=np.nan,ci_high=np.nan)
  if rec['chemical_systems']>=5:
   clusters=[v[d].to_numpy() for _,v in g.groupby('chemical_system',sort=True)]; K=len(clusters)
   draws=rng.integers(0,K,size=(B,K)); med=np.array([np.median(np.concatenate([clusters[i] for i in row])) for row in draws]); rec['ci_low'],rec['ci_high']=np.quantile(med,[.025,.975])
  out.append(rec)
f=pd.DataFrame(out); f.to_csv(O/'fixed_window_summary.csv',index=False)
# R6 vs R10 paired by material + kdist; outcome-blind grouping with complete observed window on both levels.
q=w[w.rgkmax.eq(6)].merge(w[w.rgkmax.eq(10)],on=['material_id','chemical_system','cohort','kdist'],suffixes=('_R6','_R10'),validate='one_to_one'); q.to_csv(O/'matched_R6_R10_window.csv',index=False)
# Matched cross-cutoff difference of pair-level window summaries; negative indicates larger reduction at R10.
rng2=np.random.default_rng(20261220); contrasts=[]
for c in ['all','development','independent']:
 g=q.copy() if c=='all' else q[q.cohort.eq(c)].copy()
 for d in metrics:
  g['diff']=g[d+'_R10']-g[d+'_R6']; clusters=[v['diff'].to_numpy() for _,v in g.groupby('chemical_system',sort=True)]; K=len(clusters)
  med=np.array([np.median(np.concatenate([clusters[i] for i in row])) for row in rng2.integers(0,K,size=(B,K))]); lo,hi=np.quantile(med,[.025,.975])
  contrasts.append(dict(cohort=c,metric=d,chemical_systems=K,**descriptive(g['diff']),ci_low=lo,ci_high=hi))
pd.DataFrame(contrasts).to_csv(O/'matched_cross_cutoff_contrasts.csv',index=False)
# Attrition-aware fixed cohort through loop 15/20 for F->S, as a descriptive sensitivity comparison only.
ret=[]
for c in ['all','development','independent']:
 g=p[(p.rgkmax==10)&p.transition.eq('F→S')&(True if c=='all' else p.cohort.eq(c))]
 for end in (10,15,20):
  zz=z[z.pair_id.isin(g.pair_id)&z.loop.between(2,end)]; ids=zz.groupby('pair_id').size().loc[lambda x:x==end-1].index
  for loop in [2,5,10,15,20]:
   if loop>end:continue
   v=zz[zz.loop.eq(loop)&zz.pair_id.isin(ids)]
   for d in metrics:ret.append(dict(cohort=c,complete_through=end,loop=loop,metric=d,**descriptive(v[d])))
pd.DataFrame(ret).to_csv(O/'fixed_survivor_sensitivity.csv',index=False)
# Descriptive rank separation, not trained/evaluated predictor: only initially confirmed failed, high-eta resolved.
# AUC = P(recovery score > persistent-failure score), with midrank ties; lower ratios scored as more recovery-like.
rank=[]
for R,c,tr,g in groups(p):
 if R!=10 or tr!='all':continue
 for loop in range(2,11):
  zz=z[z.loop.eq(loop)&z.pair_id.isin(g.pair_id)&z.transition.isin(['F→S','F→F'])]
  for d in metrics:
   x=-zz[zz.transition.eq('F→S')][d].to_numpy(); y=-zz[zz.transition.eq('F→F')][d].to_numpy()
   auc=mannwhitneyu(x,y,alternative='two-sided').statistic/(len(x)*len(y)) if len(x)*len(y) else np.nan
   rank.append(dict(cohort=c,loop=loop,metric=d,recovered_n=len(x),persistent_n=len(y),descriptive_rank_auc=auc))
pd.DataFrame(rank).to_csv(O/'exploratory_rank_separation.csv',index=False)
# Figure: resolved groups at R10, median and IQR, full available-pair coverage.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
colors={'F→S':'#2166ac','S→S':'#21835b','F→F':'#c17c12','S→F':'#a23b49'}
fig,axes=plt.subplots(2,2,figsize=(10,6.8),layout='constrained')
for ax,d,title in zip(axes[0],metrics,['(a) RMS potential change','(b) Absolute energy change']):
 for tr,col in colors.items():
  v=s[(s.rgkmax==10)&s.cohort.eq('all')&s.transition.eq(tr)&s.metric.eq(d)&s.n.gt(0)]
  x=v.loop.to_numpy(); ax.plot(x,v['median'].to_numpy(),color=col,label=f'{tr} (n={v.total_pairs.iloc[0]})',lw=2)
  ax.fill_between(x,v.q25.to_numpy(),v.q75.to_numpy(),color=col,alpha=.12)
 ax.axhline(0,color='.45',lw=.8); ax.axvline(10,color='.5',ls=':',lw=1); ax.axvspan(2,10,color='.6',alpha=.08); ax.set(xlabel='SCF loop',ylabel='log₁₀(high η / low η)',title=title,xlim=(2,20)); ax.set_xticks([2,5,10,15,20])
axes[0,0].legend(frameon=False,fontsize=8,loc='best')
ax=axes[1,0]
for tr,col in colors.items():
 v=s[(s.rgkmax==10)&s.cohort.eq('all')&s.transition.eq(tr)&s.metric.eq(metrics[0])]; ax.step(v.loop,v.n,where='mid',color=col,lw=2,label=tr)
ax.axvline(10,color='.5',ls=':',lw=1); ax.set(title='(c) Available matched pairs',xlabel='SCF loop',ylabel='Pair count',xlim=(2,20),ylim=(0,94));ax.set_xticks([2,5,10,15,20])
ax=axes[1,1]
for R,col in [(6,'#6d757b'),(10,'#2166ac')]:
 ids=q['pair_id_R'+str(R)]; zz=z[z.pair_id.isin(ids)&z.loop.le(10)]; v=zz.groupby('loop')[metrics[0]].agg(median='median',q25=lambda x:x.quantile(.25),q75=lambda x:x.quantile(.75)).reset_index();ax.plot(v.loop,v['median'],color=col,lw=2,label=f'RGKMAX={R}');ax.fill_between(v.loop.to_numpy(),v.q25.to_numpy(),v.q75.to_numpy(),color=col,alpha=.12)
ax.axhline(0,color='.5',lw=.8);ax.set(title='(d) Matched R6/R10 (165 per level)',xlabel='SCF loop',ylabel='log₁₀ potential-change ratio',xlim=(2,10));ax.legend(frameon=False,fontsize=8)
for ext in ('png','svg','pdf'):fig.savefig(O/f'Fig_SCF_extended_trajectories.{ext}',dpi=600 if ext=='png' else None)
plt.close(fig)
report={'pairs':len(p),'raw_diagnostic_rows':len(t),'first_available_loop':int(t.loop.min()),'complete_window_pairs':len(w),'R6_complete':int(w.rgkmax.eq(6).sum()),'R10_complete':int(w.rgkmax.eq(10).sum()),'matched_R6_R10_complete':len(q),'R10_resolved_pairs':int((p.rgkmax.eq(10)&p.transition.isin(resolved)).sum()),'bootstrap_replicates':B,'seed':20261220,'notes':'Retrospective; fixed window chosen for shared coverage, not preregistered. Pointwise exploratory bootstrap intervals conditional on observed pair groups. Later curves use changing risk sets, no imputation. Rank AUC describes retrospective separation, not predictive validation.'}
(O/'extended_trajectory_report.json').write_text(json.dumps(report,indent=2))
print(report)
print('\nR10 recovered iteration summaries:');print(s[(s.rgkmax==10)&s.cohort.eq('all')&s.transition.eq('F→S')&s.loop.isin([2,3,5,10,15,20])].to_string(index=False))
print('\nFixed window:');print(f[(f.rgkmax==10)&f.transition.isin(['F→S','F→F','S→S','S→F','all','resolved'])].to_string(index=False))
print('\nR6 all:');print(f[(f.rgkmax==6)&f.cohort.eq('all')&f.transition.eq('all')].to_string(index=False))
print('\nRank:');print(pd.DataFrame(rank).loc[lambda x:x.loop.isin([2,5,10])].to_string(index=False))
