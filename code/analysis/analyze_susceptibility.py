from pathlib import Path
import argparse,tarfile,json,hashlib
import numpy as np,pandas as pd
from scipy.stats import rankdata, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=argparse.ArgumentParser();P.add_argument('--root',type=Path,default=Path('/path/to/analysis_inputs'));P.add_argument('--out',type=Path,default=Path('/path/to/analysis_inputs/DG10_4C'));a=P.parse_args();R=a.root;O=a.out;O.mkdir(parents=True,exist_ok=True)
paths=['DG5_Final_Validation_Data.tar.gz','DG_2R_material_descriptors.csv','DG4_1_ML_development_dataset.tar.gz','DG10_4A/canonical_energy_audit.csv','DG10_2_analysis/matched_pairs.csv']
sha={f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in paths}
with tarfile.open(R/paths[0]) as t:
 j=pd.DataFrame(json.load(t.extractfile('elk_dataset/dataset.json')))
 d=pd.read_csv(t.extractfile('ml_development_v1/dg4_6/DG4_6_Batch_D_features.csv'))
with tarfile.open(R/paths[2]) as t:
 dev=pd.read_csv(t.extractfile('development_materials_63.csv'))
x=pd.read_csv(R/paths[3]);p=pd.read_csv(R/paths[4]); desc=pd.read_csv(R/paths[1]);assert len(j)==1321 and len(x)==1260 and x.point_id.is_unique
j=j[j.point_id.isin(x.point_id)].copy(); assert len(j)==1260
j=j.merge(x[['point_id','batch','label','chemical_system','structure_hash','material_id','R','eta','kdist']],on='point_id',suffixes=('','_audit'),validate='one_to_one');assert (j.scientific_label.fillna('UNRESOLVED')==j.label).all()
for c in ['structure_hash','material_id']: assert (j[c]==j[c+'_audit']).all()
for c,b in [('rgkmax','R'),('eta_G','eta'),('kdist_invA','kdist')]: assert np.allclose(j[c],j[b])
assert j.groupby('material_id').size().eq(15).all();
expected=set([(k,r,e) for k in [.06,.24] for r in [6.,10.] for e in [1.,1.4]]+[(.06,8.,1.2),(.24,8.,1.2),(.12,6.,1.2),(.12,10.,1.2),(.12,8.,1.),(.12,8.,1.4),(.12,8.,1.2)])
for _,h in j.groupby('material_id'): assert set(zip(h.kdist,h.R,h.eta))==expected
assert j.groupby('material_id').rmt_avg_bohr.nunique().eq(1).all()
assert j.groupby('material_id').batch.nunique().eq(1).all()
assert j.groupby('material_id').structure_hash.nunique().eq(1).all()
# Check the exact archived 24 descriptors against source, for all selected materials.
d['batch']='D'; d=d.drop_duplicates('material_id');features=[c for c in dev.columns if c not in ['material_id','formula','batch','chemical_system','prototype_family']];assert len(features)==24
f=pd.concat([dev,d[dev.columns]],ignore_index=True); assert len(f)==84 and f.material_id.is_unique
s=desc.rename(columns={'mc3d_id':'material_id'});f=f.merge(s[['material_id','structure_hash','volume_A3','chemical_system','prototype_family']+features],on='material_id',suffixes=('','_source'),validate='one_to_one')
for c in features: assert np.allclose(f[c],f[c+'_source'],rtol=1e-12,atol=1e-12)
for c in ['chemical_system','prototype_family']:assert (f[c]==f[c+'_source']).all()
for c in features+['chemical_system','prototype_family']:f.drop(columns=c+'_source',inplace=True)
meta=j.groupby('material_id',as_index=False).agg(rmt_avg_bohr=('rmt_avg_bohr','first'),hash_registry=('structure_hash','first'),batch_registry=('batch','first'),chem_registry=('chemical_system','first'));f=f.merge(meta,on='material_id',validate='one_to_one');assert (f.structure_hash==f.hash_registry).all() and (f.batch==f.batch_registry).all() and (f.chemical_system==f.chem_registry).all();f.drop(columns=['hash_registry','batch_registry','chem_registry'],inplace=True)
assert not set(f[f.batch!='D'].chemical_system)&set(f[f.batch=='D'].chemical_system)
assert f.chemical_system.nunique()==81
# fixed denominators: confirmed failures lower bound, not calling unresolved successes.
rows=[]
for mid,g in j.groupby('material_id'):
 z={'material_id':mid}
 for nam,h in [('all',g),('R10',g[g.R==10]),('R6',g[g.R==6])]:
  n=len(h);assert n==(15 if nam=='all' else 5)
  F=(h.label=='SCF_FAILURE').sum();S=(h.label=='SCF_SUCCESS').sum();U=n-F-S
  z.update({f'{nam}_F':F,f'{nam}_S':S,f'{nam}_U':U,f'{nam}_failure_burden':F/n,f'{nam}_non_success':(F+U)/n,f'{nam}_resolved_failure':F/(F+S) if F+S else np.nan})
 h=g[g.kdist.isin([.06,.24]) & g.eta.isin([1.,1.4]) & g.R.isin([6,10])];assert len(h)==8
 trans={}
 for rr in [6,10]:
  pairs=h[h.R==rr].pivot(index='kdist',columns='eta',values='label');assert pairs.shape==(2,2)
  lo=pairs[1.];hi=pairs[1.4];ls=lo.eq('SCF_SUCCESS');hs=hi.eq('SCF_SUCCESS');lu=lo.eq('UNRESOLVED');hu=hi.eq('UNRESOLVED');lf=lo.eq('SCF_FAILURE');hf=hi.eq('SCF_FAILURE')
  z[f'R{rr}_eta_gain']=(hs.astype(int)-ls.astype(int)).mean();z[f'R{rr}_eta_gain_min']=(hs.astype(int)-(ls|lu).astype(int)).mean();z[f'R{rr}_eta_gain_max']=((hs|hu).astype(int)-ls.astype(int)).mean();z[f'R{rr}_recovery_count']=(lf&hs).sum();z[f'R{rr}_initial_F']=lf.sum();z[f'R{rr}_initial_F_high_U']=(lf&hu).sum();z[f'R{rr}_persistent_F']=(lf&hf).sum();z[f'R{rr}_reversal']=(ls&hf).sum();z[f'R{rr}_all_resolved']=not (lu|hu).any();trans[rr]=(hs.astype(int)-ls.astype(int),~(lu|hu))
 z['interaction']=z['R10_eta_gain']-z['R6_eta_gain'];z['interaction_min']=z['R10_eta_gain_min']-z['R6_eta_gain_max'];z['interaction_max']=z['R10_eta_gain_max']-z['R6_eta_gain_min'];valid=trans[6][1]&trans[10][1];z['interaction_resolved_pairs']=int(valid.sum());z['interaction_resolved']=(trans[10][0]-trans[6][0])[valid].mean();z['R10_recovery_burden']=z['R10_recovery_count']/2;z['R10_recovery_conditional']=z['R10_recovery_count']/z['R10_initial_F'] if z['R10_initial_F'] else np.nan
 rows.append(z)
m=f.merge(pd.DataFrame(rows),on='material_id',validate='one_to_one');m['cohort']=np.where(m.batch=='D','independent','development');m['reciprocal_volume_proxy']=m.volume_A3/m.rmt_avg_bohr**3
# Remove near-zero numerical artifacts and near-equal lattice ratios prior to ranking; keep original raw descriptors in table.
cols=['primitive_natoms','volume_A3','volume_per_atom_A3','density_g_cm3','reciprocal_max_invA','lattice_anisotropy','nearest_neighbor_mean_A','nearest_neighbor_std_A','atomic_number_mean','electronegativity_std','composition_entropy','rmt_avg_bohr']
endpoints=['all_failure_burden','R10_failure_burden','R10_recovery_burden','interaction']
assert np.isfinite(m[cols+endpoints]).all().all()
# Check pairing against independent previous extraction.
assert len(p)==336 and (p.rgkmax==10).sum()==168
point_labels=x.set_index('point_id').label.map({'SCF_SUCCESS':'S','SCF_FAILURE':'F','UNRESOLVED':'U'})
assert (p.low_id.map(point_labels)+'→'+p.high_id.map(point_labels)==p.transition).all()
assert p.low_id.is_unique and p.high_id.is_unique
assert m.R10_recovery_count.sum()==(p.query('rgkmax==10').transition=='F→S').sum()==87
assert m.all_F.sum()==199 and m.all_U.sum()==47 and m.all_S.sum()==1014
m.to_csv(O/'material_susceptibility.csv',index=False)
rounded=m.copy();rounded[cols]=rounded[cols].round(8);rounded.loc[rounded.nearest_neighbor_std_A.abs()<1e-6,'nearest_neighbor_std_A']=0
# Group average of material responses and features, then rank, equal weight per chemical system.
# Permutation test: group-level label shuffle. Bootstrap: chemical-system resampling. BH across the full 48 development comparisons.
seed=20261220;rng=np.random.default_rng(seed);B=4000;P=9999

def ranknorm(arr,axis=-1):
 r=rankdata(arr,axis=axis);r=r-r.mean(axis=axis,keepdims=True);n=np.linalg.norm(r,axis=axis,keepdims=True);return np.divide(r,n,out=np.full_like(r,np.nan,dtype=float),where=n>0)
def corr(x,y):
 if len(x)<3 or np.unique(x).size<2 or np.unique(y).size<2:return np.nan
 return float(np.dot(ranknorm(x),ranknorm(y)))

def stats(data,cohort):
 g=data.groupby('chemical_system',sort=True)[cols+endpoints].mean();n=len(g);idx=rng.integers(0,n,(B,n));perm=np.array([rng.permutation(n) for _ in range(P)])
 out=[]
 for y in endpoints:
  yv=g[y].to_numpy();yr=ranknorm(yv);yb=ranknorm(yv[idx]);yp=yr[perm]
  for c in cols:
   xv=g[c].to_numpy();r=corr(xv,yv);xb=ranknorm(xv[idx]);boot=np.sum(xb*yb,axis=1);lo,hi=np.nanpercentile(boot,[2.5,97.5]);pv=(1+np.sum(np.abs(np.sum(yp*ranknorm(xv),axis=1))>=abs(r)-1e-14))/(P+1)
   out.append(dict(cohort=cohort,response=y,descriptor=c,n_groups=n,rho=r,ci_low=lo,ci_high=hi,permutation_p=pv,bootstrap_valid=np.isfinite(boot).sum()))
 out=pd.DataFrame(out);order=np.argsort(out.permutation_p.to_numpy());q=np.empty(len(out));q[order]=np.minimum(1,np.minimum.accumulate((out.permutation_p.to_numpy()[order]*len(out)/np.arange(1,len(out)+1))[::-1])[::-1]);out['BH_q']=q;return out
results=pd.concat([stats(rounded[rounded.cohort==s],s) for s in ['development','independent']],ignore_index=True);results.to_csv(O/'descriptor_associations.csv',index=False)
# Prototype rank-centering as descriptive sensitivity, no p-value (group/prototype crossing and small cells).
sens=[]
for cohort,h in rounded.groupby('cohort'):
 for y in endpoints:
  for c in cols:
   a=h[[c,y,'chemical_system','prototype_family']].copy();a['rx']=rankdata(a[c]);a['ry']=rankdata(a[y]);a['rx']=a.rx-a.groupby('prototype_family').rx.transform('mean');a['ry']=a.ry-a.groupby('prototype_family').ry.transform('mean');g=a.groupby('chemical_system')[['rx','ry']].mean();r=g.rx.corr(g.ry) if g.rx.std()>1e-12 and g.ry.std()>1e-12 else np.nan
   # alternate scientific resolved fraction and operational failure burden; for interaction fully resolved material means (may differ denominator).
   alts={'all_failure_burden':['all_resolved_failure','all_non_success'],'R10_failure_burden':['R10_resolved_failure','R10_non_success'],'R10_recovery_burden':['R10_recovery_conditional'],'interaction':['interaction_resolved']}[y]
   z=dict(cohort=cohort,response=y,descriptor=c,prototype_rank_centered_r=r)
   for alt in alts:
    t=h[[c,alt,'chemical_system']].dropna().groupby('chemical_system')[[c,alt]].mean();z[alt+'_rho']=corr(t[c].to_numpy(),t[alt].to_numpy());z[alt+'_n']=len(t)
   sens.append(z)
sens=pd.DataFrame(sens);sens.to_csv(O/'association_sensitivity.csv',index=False)
# Descriptive prototype and repeated chemistry outcomes.
proto=m.groupby(['cohort','prototype_family']).agg(materials=('material_id','size'),S=('all_S','sum'),F=('all_F','sum'),U=('all_U','sum'),R10_F=('R10_F','sum'),R10_U=('R10_U','sum'),recoveries=('R10_recovery_count','sum'),initial_F=('R10_initial_F','sum'),interaction_mean=('interaction','mean')).reset_index();proto['failure_burden']=proto.F/(15*proto.materials);proto.to_csv(O/'prototype_summary.csv',index=False)
repeat=m[m.chemical_system.duplicated(False)][['chemical_system','material_id','formula','prototype_family','all_F','all_U','R10_F','R10_U','R10_recovery_count','interaction']].sort_values('chemical_system');repeat.to_csv(O/'shared_chemistry_examples.csv',index=False)
# Correlation of descriptors and physically motivated G-vector proxy, separate from primary testing family.
rounded[cols].corr(method='spearman').to_csv(O/'descriptor_collinearity.csv')
# Geometric reciprocal-space count estimate at R10, eta 1.4: N approximately V Gmax^3/(6 pi^2),
# V converted from angstrom^3 to bohr^3, Gmax in bohr^-1. This is a representation-size check, not an accuracy test.
gv=p.query('rgkmax==10').groupby('material_id',as_index=False).agg(observed_G=('high_g_vectors','mean'),low_G=('low_g_vectors','mean'));gv=gv.merge(m[['material_id','cohort','chemical_system','volume_A3','rmt_avg_bohr']],on='material_id',validate='one_to_one');gv['predicted_G']=(gv.volume_A3/0.529177210903**3)*(28/gv.rmt_avg_bohr)**3/(6*np.pi**2);gv['observed_over_predicted']=gv.observed_G/gv.predicted_G;gv.to_csv(O/'reciprocal_representation_check.csv',index=False)
# All candidate associations plotted, no selective deletion.
lab=['Atoms/cell','Cell volume','Volume/atom','Density','Max. reciprocal length','Lattice anisotropy','Mean nearest neighbor','NN distance spread','Mean atomic number','Electronegativity spread','Composition entropy','Mean muffin-tin radius']
elab=['Confirmed failures / 15','R10 failures / 5','R10 recoveries / 2','Cutoff interaction']
fig,axs=plt.subplots(1,2,figsize=(10.6,6.1),layout='constrained',sharey=True)
for ax,co in zip(axs,['development','independent']):
 h=results[results.cohort==co].set_index(['descriptor','response']);v=np.array([[h.loc[(c,y),'rho'] for y in endpoints] for c in cols]);im=ax.imshow(v,vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto');ax.set_xticks(range(4),elab,rotation=35,ha='right');ax.set_yticks(range(len(cols)),lab);ax.set_title(f'{co.capitalize()} ({int(h.n_groups.iloc[0])} chemical systems)');
 for i,c in enumerate(cols):
  for k,y in enumerate(endpoints):
   q=h.loc[(c,y),'BH_q'];ax.text(k,i,f'{v[i,k]:.2f}'+('*' if q<.05 else ''),ha='center',va='center',fontsize=8,color='white' if abs(v[i,k])>.58 else 'black')
fig.colorbar(im,ax=axs,label='Chemical-system-level Spearman correlation',shrink=.82);fig.suptitle('Descriptor associations with material-dependent numerical susceptibility',fontsize=13)
for ext in ['pdf','png','svg']:fig.savefig(O/f'Fig_material_descriptor_associations.{ext}',dpi=400)
plt.close(fig)
report={'input_sha256':sha,'n_materials':len(m),'n_groups':int(m.chemical_system.nunique()),'seed':seed,'bootstrap_replicates':B,'permutations':P,'descriptor_family':cols,'endpoints':endpoints,'development_BH_significant':results.query("cohort=='development' and BH_q<0.05").to_dict('records'),'independent_BH_significant':results.query("cohort=='independent' and BH_q<0.05").to_dict('records'),'G_vector_geometric_check':{'spearman':corr(gv.predicted_G.to_numpy(),gv.observed_G.to_numpy()),'median_observed_over_predicted':float(gv.observed_over_predicted.median()),'n_materials':len(gv)},'cohort_summary':m.groupby('cohort').agg(materials=('material_id','size'),groups=('chemical_system','nunique'),confirmed_failures=('all_F','sum'),unresolved=('all_U','sum'),materials_with_failure=('all_F',lambda x:int((x>0).sum())),R10_recovery_count=('R10_recovery_count','sum'),R10_initial_F=('R10_initial_F','sum'),R10_materials_with_recovery=('R10_recovery_count',lambda x:int((x>0).sum())),mean_interaction=('interaction','mean')).reset_index().to_dict('records')}
(O/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report['cohort_summary'],indent=2));print(results.sort_values(['cohort','BH_q']).groupby('cohort').head(10).to_string(index=False));print(repeat.to_string(index=False))
