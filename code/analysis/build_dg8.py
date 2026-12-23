#!/usr/bin/env python3
"""Generate publication figures and tables from immutable DG4–DG7 sources. No DFT or fitting."""
import argparse, hashlib, io, json, tarfile, shutil, platform
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve, confusion_matrix, matthews_corrcoef, brier_score_loss, log_loss
import sklearn

ap=argparse.ArgumentParser(); ap.add_argument('--sources',type=Path,default=Path('/path/to/analysis_inputs')); ap.add_argument('--output',type=Path,default=Path(__file__).parent); args=ap.parse_args(); src=args.sources; out=args.output
for p in ['figures','tables','data','provenance']: (out/p).mkdir(parents=True,exist_ok=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
source_names=['DG5_Final_Validation_Data.tar.gz','DG4_1_ML_development_dataset.tar.gz','DG6_execution_timing.csv','DG6_schedule_replay.csv','DG6_cost_report.json','DG7_audit_evidence.json','DG6_execution_metadata.json.gz']
source_hash={n:sha((src/n).read_bytes()) for n in source_names}
a=tarfile.open(src/source_names[0]); b=tarfile.open(src/source_names[1]); prefix='ml_development_v1/dg4_6/'
read=lambda t,n:t.extractfile(n).read()
j=lambda t,n:json.loads(read(t,n))
readcsv=lambda t,n:pd.read_csv(io.BytesIO(read(t,n)),float_precision='round_trip')
freeze=j(a,prefix+'DG4_6_freeze_manifest.json'); protocol=j(a,prefix+'DG4_6_prospective_protocol.json'); audit=j(a,'ml_development_v1/dg5_final_validation/DG5_3_final_audit.json'); ev=json.loads((src/source_names[5]).read_text()); cost=json.loads((src/source_names[4]).read_text())
assert audit['audit_status']=='PASS' and not audit['integrity_issues']; assert ev['integrity']=='PASS'; assert source_hash[source_names[0]]==cost['source_sha256']['final_archive']; assert source_hash[source_names[-1]]==cost['source_sha256']['metadata']
for line in read(a,prefix+'SHA256SUMS').decode().splitlines():
 h,n=line.split(maxsplit=1); assert sha(read(a,prefix+n.strip()))==h,n
for n,h in freeze['source_hashes'].items(): assert sha(read(b,n))==h,n
registry_bytes=read(a,'elk_dataset/dataset.json'); assert sha(registry_bytes)==audit['registry_sha256']; reg=pd.DataFrame(json.loads(registry_bytes)); mats=pd.DataFrame(audit['material_results']); assert len(mats)==84 and mats.material_id.is_unique
assert len(reg)==1321 and reg.point_id.is_unique
prod=reg.drop(columns=['prototype_family','run_dir','source_structure']).merge(mats[['material_id','batch','chemical_system','prototype']],on='material_id',validate='many_to_one'); assert len(prod)==1260 and prod.point_id.is_unique
prod['outcome']=np.select([prod.binary_target.eq(1),prod.binary_target.eq(0)],['Success','Confirmed failure'],default='Unresolved'); prod['cohort']=np.where(prod.batch.eq('D'),'Independent','Development'); prod['warning_success']=prod.binary_target.eq(1)&prod.raw_status.eq('SUCCESS_WITH_WARNINGS'); prod['failure_subclass']=prod.failure_subclass.map(lambda x:';'.join(x)); prod['elements']=prod.elements.map(lambda x:';'.join(x)); prod['ngridk']=prod.ngridk.map(lambda x:'x'.join(map(str,x)))
dev=prod[prod.batch.ne('D')].copy(); test=prod[prod.batch.eq('D')].copy(); assert len(dev)==945 and len(test)==315 and not set(dev.chemical_system)&set(test.chemical_system)
pr=readcsv(a,prefix+'DG4_6_Batch_D_frozen_predictions.csv'); assert pr.point_id.is_unique and set(pr.point_id)==set(test.point_id)
join=pr.merge(test[['point_id','binary_target','raw_status','execution_class','outcome','warning_success','structure_hash']],on='point_id',validate='one_to_one',suffixes=('','_actual')); assert (join.structure_hash==join.structure_hash_actual).all(); join=join.drop(columns='structure_hash_actual')
for n,d in [('production_1260',prod),('holdout_predictions_and_outcomes_315',join),('materials_84',mats)]: d.to_csv(out/'data'/f'{n}.csv',index=False)
# Preserve exact bytes of frozen and development inputs, excluding local path-bearing history reports and raw metadata.
for n in ['DG4_6_Batch_D_features.csv','DG4_6_Batch_D_frozen_predictions.csv','DG4_6_frozen_models.json','DG4_6_freeze_manifest.json','DG4_6_prospective_protocol.json','dg4_3_baselines.py','dg4_5g_safeguards.py','dg4_6_freeze.py']:(out/'provenance'/n).write_bytes(read(a,prefix+n))
for n in ['development_all_945.csv','development_labeled_910.csv','development_materials_63.csv','DG4_1_dataset_manifest.json']:(out/'data'/n).write_bytes(read(b,n))
for n in ['DG7_audit_evidence.json','DG6_cost_report.json']:
 # omit local path from derived report; original input hash retained
 q=json.loads((src/n).read_text()); q.pop('unmeasured_interruption',None); (out/'provenance'/n).write_text(json.dumps(q,indent=2)+'\n')
for n in ['DG6_cost_replay.py']:
 if (src/n).exists(): shutil.copyfile(src/n,out/'provenance'/n)
timing=pd.read_csv(src/source_names[2]); replay=pd.read_csv(src/source_names[3]); assert len(timing)==1260 and timing.point_id.is_unique and set(timing.point_id)==set(prod.point_id)
assert abs(timing.seconds.sum()/3600-cost['production_hours'])<1e-9
# retain timing fields relevant to analysis, excluding host and local absolute timestamps in the shareable table.
timing.drop(columns=['host','start','finish']).to_csv(out/'data'/'execution_timings_1260.csv',index=False); replay.to_csv(out/'data'/'schedule_replay_315x6.csv',index=False)
metrics=[]; curves={}
for endpoint in ['scientific','operational']:
 d=join[join.binary_target.notna()].copy() if endpoint=='scientific' else join.copy()
 y=(d.binary_target.ne(1)).astype(int).to_numpy()
 for label,pc,fc in [('B3',f'{endpoint}_B3_p',f'{endpoint}_B3_risk_flag'),('ML',f'{endpoint}_route_p',f'{endpoint}_risk_flag')]:
  p=d[pc].to_numpy(); f=d[fc].astype(int).to_numpy(); tn,fp,fn,tp=confusion_matrix(y,f,labels=[0,1]).ravel(); row={'endpoint':endpoint,'model':label,'n':len(d),'AP':average_precision_score(y,p),'AUC':roc_auc_score(y,p),'Brier':brier_score_loss(y,p),'log_loss':log_loss(y,p),'recall':tp/(tp+fn),'FPR':fp/(fp+tn),'precision':tp/(tp+fp),'MCC':matthews_corrcoef(y,f),'balanced_accuracy':.5*(tp/(tp+fn)+tn/(tn+fp)),'TP':int(tp),'FP':int(fp),'TN':int(tn),'FN':int(fn)}
  for k,v in ev['endpoints'][endpoint][label].items(): assert np.isclose(row[k],v,rtol=1e-10,atol=1e-12),(endpoint,label,k,row[k],v)
  metrics.append(row); curves[endpoint,label]=(y,p)
md=pd.DataFrame(metrics); md.to_csv(out/'tables'/'T3_independent_metrics.csv',index=False)
# Tabular design, outcome and provenance evidence
counts=prod.groupby(['batch','outcome']).size().unstack(fill_value=0).reindex(columns=['Success','Confirmed failure','Unresolved']); counts['Total']=counts.sum(axis=1); counts.loc['All']=counts.sum(); counts.to_csv(out/'tables'/'T1_batch_outcomes.csv')
proto=mats.groupby(['prototype','batch']).size().unstack(fill_value=0); proto['Development']=proto[['A','B','C']].sum(axis=1); proto['Total']=proto.Development+proto.D; proto.to_csv(out/'tables'/'S1_prototype_counts.csv')
design=prod.groupby(['cohort','kdist_invA','rgkmax','eta_G','outcome']).size().unstack(fill_value=0).reindex(columns=['Success','Confirmed failure','Unresolved'],fill_value=0).reset_index(); design['n']=design[['Success','Confirmed failure','Unresolved']].sum(axis=1); design['recorded_success_fraction']=design.Success/design.n; design.to_csv(out/'tables'/'T2_design_outcomes.csv',index=False)
inter=[]
for cohort,g in prod.groupby('cohort'):
 z=g[g.kdist_invA.isin([.06,.24]) & g.rgkmax.isin([6,10]) & g.eta_G.isin([1,1.4])].copy(); z['success']=z.binary_target.eq(1).astype(int); piv=z.pivot(index=['material_id','kdist_invA'],columns=['rgkmax','eta_G'],values='success'); vals={f'R{r}_eta{e}':piv[(r,e)].mean() for r in [6,10] for e in [1.,1.4]}; diff=(piv[(10,1.4)]-piv[(10,1.)])-(piv[(6,1.4)]-piv[(6,1.)]); inter.append({'cohort':cohort,'matched_material_kdist_pairs':len(piv),**vals,'interaction':diff.mean()})
inter=pd.DataFrame(inter); assert np.isclose(inter.loc[inter.cohort.eq('Independent'),'interaction'].iloc[0],ev['D_interaction']['estimate']); inter.to_csv(out/'tables'/'T2b_interaction.csv',index=False)
ci=[]
for e in ['scientific','operational']:
 for k,(lo,hi) in zip(['AP','recall','FPR','Brier'],ev['endpoints'][e]['paired_CI_AP_recall_FPR_Brier']):
  d=md[md.endpoint.eq(e)].set_index('model'); ci.append({'endpoint':e,'metric':k,'ML_minus_B3':d.loc['ML',k]-d.loc['B3',k],'CI95_low':lo,'CI95_high':hi,'method':'paired chemical-system cluster bootstrap; DG7; 10000 replicates; seed 20261207'})
ci=pd.DataFrame(ci); ci.to_csv(out/'tables'/'T4_paired_intervals.csv',index=False)
tc=timing.assign(outcome=np.select([timing.target.eq(1),timing.target.eq(0),timing.timeout],['Success','Confirmed failure','Timeout'],default='Other unresolved')); ct=tc.groupby(['batch','outcome']).seconds.agg(['count','sum','median']).reset_index(); ct['hours']=ct['sum']/3600; ct.to_csv(out/'tables'/'T5_cost_by_batch_and_outcome.csv',index=False)
ranks=[]
for p,q in cost['rank_replay'].items(): ranks.append({'policy':p,**{f'hours_to_{k}':v for k,v in q['hours_to_success_counts'].items()},'attempts_to_all_successes':q['attempts_to_all_successes'],'hours_all_315':q['hours_for_all_315'],'CI_gain_low':q.get('paired_gain_hours_percentile95',[None,None])[0],'CI_gain_high':q.get('paired_gain_hours_percentile95',[None,None])[1]})
pd.DataFrame(ranks).to_csv(out/'tables'/'T6_schedule_milestones.csv',index=False); pd.DataFrame(cost['paired_eta_replay']).T.to_csv(out/'tables'/'S2_paired_eta_replay.csv'); pd.DataFrame(cost['screening']).T.to_csv(out/'tables'/'S3_risk_screening.csv'); pd.DataFrame([ev['post_hoc_clean_success_sensitivity']]).to_csv(out/'tables'/'S4_clean_success_sensitivity.csv',index=False)
join.loc[join.binary_target.eq(0)&join.scientific_risk_flag.eq(0)].to_csv(out/'tables'/'S5_missed_failures.csv',index=False)
# figures
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'figure.dpi':150,'savefig.dpi':600,'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False,'xtick.labelsize':9,'ytick.labelsize':9})
BLUE='#176D9C'; ORANGE='#D97729'; GRAY='#88949E'; GREEN='#32856B'; DARK='#263746'; PURPLE='#7656A0';
figures=[]
def save(fig,name):
 fig.savefig(out/'figures'/f'{name}.pdf',bbox_inches='tight'); fig.savefig(out/'figures'/f'{name}.png',dpi=600,bbox_inches='tight'); fig.savefig(out/'figures'/f'{name}.svg',bbox_inches='tight'); figures.append((name,fig));
def letter(ax,l):ax.text(-.11,1.06,l,transform=ax.transAxes,weight='bold',fontsize=12)
# Figure 1: scope and outcome data, distinguish four batch sets
fig,axs=plt.subplots(1,2,figsize=(7.4,3.5),layout='constrained',gridspec_kw={'width_ratios':[1,1.05]}); ax=axs[0]; labels=['Rocksalt','CsCl','Zincblende','Wurtzite','Cubic perovskite','BCC','FCC','Rutile','Corundum','Diamond','Fluorite family']; keys=['ROCKSALT_AB','CSCL_AB','ZINCBLENDE_AB','WURTZITE_AB','CUBIC_PEROVSKITE_ABO3','ELEMENT_BCC','ELEMENT_FCC','RUTILE_OXIDE','CORUNDUM_A2O3','ELEMENT_DIAMOND','FLUORITE_ANTIFLUORITE_OXIDE']; x=proto.reindex(keys); assert x.notna().all().all(),x; yy=np.arange(len(x)); ax.barh(yy,x.Development,color=BLUE,label='Development'); ax.barh(yy,x.D,left=x.Development,color=ORANGE,label='Independent'); ax.set_yticks(yy,labels);ax.invert_yaxis();ax.set_xlabel('Materials');ax.legend(loc='lower right',fontsize=8);ax.set_title('Structural coverage (84 materials)',loc='left');letter(ax,'a'); ax=axs[1]; x=counts.loc[list('ABCD')]; bottom=np.zeros(4); 
for key,c in zip(['Success','Confirmed failure','Unresolved'],[BLUE,ORANGE,GRAY]):
 v=x[key].to_numpy(); ax.bar(list('ABCD'),v,bottom=bottom,color=c,label=key); 
 for i,(vv,bb) in enumerate(zip(v,bottom)):
  if vv>=20: ax.text(i,bb+vv/2,str(vv),color='white' if c!=GRAY else DARK,ha='center',va='center',fontsize=9)
 bottom+=v
ax.set_ylim(0,350); ax.set_ylabel('Canonical configurations');ax.set_xlabel('Batch (21 materials each)');ax.set_title('Outcome accounting (1,260 points)',loc='left');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.20),ncol=2,fontsize=8);letter(ax,'b');save(fig,'Fig01_dataset')
# Figure 2: every configuration with count annotation and design order
fig,axs=plt.subplots(1,2,figsize=(7.4,4.65),sharey=True,layout='constrained'); d0=design[design.cohort.eq('Development')].sort_values(['rgkmax','eta_G','kdist_invA']); order=list(d0[['kdist_invA','rgkmax','eta_G']].itertuples(index=False,name=None)); labs=[f'{r:g}  |  {e:.1f}  |  {k:.2f}' for k,r,e in order];
for ax,cohort,l in zip(axs,['Development','Independent'],'ab'):
 d=design[design.cohort.eq(cohort)].set_index(['kdist_invA','rgkmax','eta_G']).loc[order]; arr=d[['Success','Confirmed failure','Unresolved']].to_numpy(); im=ax.imshow(arr/d.n.to_numpy()[:,None],cmap='Blues',vmin=0,vmax=1,aspect='auto');
 for i in range(15):
  for j0 in range(3): ax.text(j0,i,str(arr[i,j0]),ha='center',va='center',color='white' if arr[i,j0]/d.n.iloc[i]>.55 else DARK,fontsize=8)
 ax.set_xticks([0,1,2],['Success','Failure','Unresolved'],rotation=25,ha='right');ax.set_title(f'{cohort} (n={d.n.iloc[0]} per row)');letter(ax,l);ax.set_yticks(range(15),labs);ax.tick_params(length=0)
axs[0].set_ylabel(r'$R$  |  $\eta_G$  |  $k_{\mathrm{dist}}$ ($\AA^{-1}$)');fig.colorbar(im,ax=axs,shrink=.75,label='Outcome fraction');save(fig,'Fig02_design_outcomes')
# Figure 3 paired effect + holdout CI
fig,axs=plt.subplots(1,2,figsize=(7.4,3.1),layout='constrained'); ax=axs[0];
for _,r in inter.iterrows():
 for R,c in [(6,GREEN),(10,BLUE)]:ax.plot([1,1.4],[100*r[f'R{R}_eta1.0'],100*r[f'R{R}_eta1.4']],marker='o',color=c,ls='-' if r.cohort=='Development' else '--',lw=1.8,label=f'R={R}, {r.cohort.lower()}')
ax.set(xticks=[1,1.4],xlabel=r'Relative cutoff $\eta_G$',ylabel='Recorded SCF success (%)',ylim=(0,106));ax.grid(axis='y',alpha=.2);ax.legend(fontsize=7.5,loc='lower right');letter(ax,'a');ax=axs[1]; d=inter.set_index('cohort'); ax.axvline(0,color=GRAY,ls='--',lw=.8); ax.plot(100*d.loc['Development','interaction'],1,'o',color=BLUE); v=100*ev['D_interaction']['estimate'];lo,hi=np.array(ev['D_interaction']['CI'])*100;ax.errorbar(v,0,xerr=[[v-lo],[hi-v]],fmt='o',color=ORANGE,capsize=4); ax.set_yticks([0,1],['Independent','Development']);ax.set_xlim(-5,75);ax.set_ylim(-.7,1.7);ax.set_xlabel('Difference-in-differences (pp)'); ax.text(v,.20,f'{v:.2f} pp',ha='center',fontsize=9);ax.text(100*d.loc['Development','interaction'],1.20,f'{100*d.loc["Development","interaction"]:.2f} pp',ha='center',fontsize=9);ax.set_title('R × η interaction');letter(ax,'b');save(fig,'Fig03_cutoff_interaction')
# Figure 4 primary PR/ROC
fig,axs=plt.subplots(1,2,figsize=(7.4,3.15),layout='constrained');
for model,c in [('B3',GRAY),('ML',BLUE)]:
 y,p=curves['scientific',model]; prec,rec,_=precision_recall_curve(y,p); fpr,tpr,_=roc_curve(y,p); q=md[(md.endpoint=='scientific')&(md.model==model)].iloc[0]; axs[0].step(rec,prec,where='post',color=c,lw=1.9,label=f'{model} (AP={q.AP:.3f})');axs[1].plot(fpr,tpr,color=c,lw=1.9,label=f'{model} (AUC={q.AUC:.3f})');axs[0].plot(q.recall,q.precision,'o',color=c,ms=5);axs[1].plot(q.FPR,q.recall,'o',color=c,ms=5)
axs[0].axhline(y.mean(),ls=':',color=DARK,lw=1,label='Prevalence');axs[1].plot([0,1],[0,1],':',color=DARK,lw=1); axs[0].set(xlabel='Failure recall',ylabel='Failure precision');axs[1].set(xlabel='False-positive rate',ylabel='True-positive rate');
for ax,l in zip(axs,'ab'):ax.set(xlim=(0,1.02),ylim=(0,1.03));ax.legend(fontsize=8,loc='lower left' if l=='a' else 'lower right');letter(ax,l);ax.grid(alpha=.15)
save(fig,'Fig04_independent_discrimination')
# Figure 5 counts and paired effect forest
fig,axs=plt.subplots(1,3,figsize=(8.1,2.9),layout='constrained',gridspec_kw={'width_ratios':[1,1,2.2]});
for ax,model,l in zip(axs[:2],['B3','ML'],'ab'):
 q=md[(md.endpoint=='scientific')&(md.model==model)].iloc[0]; m=np.array([[q.TP,q.FN],[q.FP,q.TN]]);ax.imshow(m,cmap='Blues',vmin=0,vmax=249); 
 for i in range(2):
  for k in range(2):ax.text(k,i,f'{m[i,k]:.0f}',ha='center',va='center',fontsize=13,color='white' if m[i,k]>125 else DARK)
 ax.set_xticks([0,1],['Fail','Success'],rotation=35,ha='right'); ax.set_yticks([0,1],['Fail','Success'] if l=='a' else ['','']);ax.set_title(model);ax.set_xlabel('Predicted');ax.tick_params(length=0);letter(ax,l)
axs[0].set_ylabel('Observed');ax=axs[2]; q=ci[ci.endpoint.eq('scientific')].copy(); labels=['AP','Recall','FPR reduction','Brier reduction']; sign=np.array([1,1,-1,-1]); v=q.ML_minus_B3.to_numpy()*sign; low=np.minimum(q.CI95_low.to_numpy()*sign,q.CI95_high.to_numpy()*sign); high=np.maximum(q.CI95_low.to_numpy()*sign,q.CI95_high.to_numpy()*sign); yy=np.arange(4);ax.axvline(0,color=GRAY,ls='--');ax.errorbar(v,yy,xerr=[v-low,high-v],fmt='o',color=BLUE,capsize=3);ax.set_yticks(yy,labels);ax.invert_yaxis();ax.set_xlim(-.065,.27);ax.set_xlabel('Difference (positive favors ML)');ax.set_title('Paired 95% intervals');letter(ax,'c');save(fig,'Fig05_frozen_decision_performance')
# Figure 6 measured expenditure, same categories and shares
fig,axs=plt.subplots(1,2,figsize=(7.4,3.25),layout='constrained'); order=['Success','Confirmed failure','Timeout','Other unresolved']; c=[BLUE,ORANGE,PURPLE,GRAY]; agg=tc.groupby('outcome').seconds.agg(['count','sum']).reindex(order); ax=axs[0];xx=np.arange(4);w=.36;ax.bar(xx-w/2,100*agg['count']/agg['count'].sum(),w,color=BLUE,label='Point share');ax.bar(xx+w/2,100*agg['sum']/agg['sum'].sum(),w,color=ORANGE,label='Time share');ax.set_xticks(xx,['Success','SCF fail','Timeout','Other'],rotation=25,ha='right');ax.set_ylabel('Share of production (%)');ax.legend(fontsize=8);letter(ax,'a'); ax=axs[1];g=tc.groupby(['batch','outcome']).seconds.sum().unstack(fill_value=0).reindex(columns=order,fill_value=0)/3600;bot=np.zeros(4)
for k,col in zip(order,c):ax.bar(g.index,g[k],bottom=bot,color=col,label=k);bot+=g[k].to_numpy()
ax.set_ylabel('Measured execution wall time (h)');ax.set_xlabel('Batch');ax.legend(fontsize=7.5);letter(ax,'b');save(fig,'Fig06_execution_cost')
# Supplemental figure: exact step curves, not just milestones, include heuristic
fig,axs=plt.subplots(1,2,figsize=(7.4,3.3),layout='constrained',gridspec_kw={'width_ratios':[1.55,1]});ax=axs[0]
for key,label,col,style in [('actual','Original',GRAY,':'),('eta_high_rule','High-η first',PURPLE,'--'),('scientific_B3','B3',ORANGE,'-'),('scientific_ML','Scientific ML',GREEN,'-'),('operational_ML','Operational ML',BLUE,'-')]:
 d=replay[replay.policy.eq(key)].sort_values('rank');ax.step(np.r_[0,d.cum_hours],np.r_[0,d.cum_successes],where='post',label=label,color=col,ls=style,lw=1.5)
ax.set(xlabel='Cumulative execution time (h)',ylabel='Successful results delivered',xlim=(0,95),ylim=(0,257));ax.legend(fontsize=7.5,loc='lower right');letter(ax,'a');ax=axs[1];ax.axvline(0,color=GRAY,ls='--');
for i,e in enumerate(['scientific','operational']):
 q=cost['rank_replay'][e+'_ML'];v=cost['rank_replay'][e+'_B3']['hours_to_success_counts']['249']-q['hours_to_success_counts']['249'];lo,hi=q['paired_gain_hours_percentile95'];ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',color=[GREEN,BLUE][i],capsize=3)
ax.set_yticks([0,1],['Scientific','Operational']);ax.set_xlabel('Earlier last success vs B3 (h)');ax.set_xlim(-15,50);ax.invert_yaxis();ax.set_title('Paired 95% intervals');letter(ax,'b');save(fig,'FigS01_scheduling_replay')
with PdfPages(out/'DG8_Figure_Atlas.pdf') as pdf:
 for _,fig in figures:pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
# Source hash and audit manifest, record inherited intervals explicitly.
manifest={'source_sha256':source_hash,'canonical_records':len(prod),'pilot_excluded':len(reg)-len(prod),'holdout_predictions':len(join),'freeze_checksums':'PASS','development_source_checksums':'PASS','registry_hash':'PASS','identity_join':'PASS','metric_reproduction':'PASS','bootstrap_intervals':'Imported from DG7 audit and DG6 cost report; not re-bootstrapped by this plotting script','new_ELK_executions':0,'model_fits':0,'software':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__,'scikit_learn':sklearn.__version__}}
(out/'provenance'/'DG8_build_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))
