from pathlib import Path
import argparse, tarfile, gzip, json, re, hashlib
import numpy as np, pandas as pd
from scipy.stats import spearmanr
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('/path/to/analysis_inputs'));p.add_argument('--out',type=Path,default=None);a=p.parse_args();root=a.root;out=a.out or root/'DG10_4D';out.mkdir(exist_ok=True,parents=True)
x=pd.read_csv(root/'DG6_execution_timing.csv'); assert len(x)==1260 and x.point_id.is_unique
with tarfile.open(root/'DG5_Final_Validation_Data.tar.gz') as t: reg=pd.DataFrame(json.load(t.extractfile('elk_dataset/dataset.json')))
r=reg.set_index('point_id').loc[x.point_id].reset_index();assert (r.execution_class.values==x.execution_class.values).all();assert (r.structure_hash.values==x.structure_hash.values).all();assert (r.binary_target.fillna(-1).values==x.target.fillna(-1).values).all()
m=pd.read_csv(root/'DG10_4C/material_susceptibility.csv');x=x.merge(m[['material_id','chemical_system','prototype_family','density_g_cm3','volume_A3','primitive_natoms','rmt_avg_bohr']],on='material_id',validate='many_to_one');x=x.merge(r[['point_id','formula','scientific_label','scf_loops','ngridk']],on='point_id',validate='one_to_one');x['mesh_full']=x.ngridk.map(np.prod)
md=json.load(gzip.open(root/'DG6_execution_metadata.json.gz')); archived={z['point_id']:z['metadata_record']['metadata'] for z in md['production_points']}; assert len(archived)==1260
raw=[];env=set();protocols=set();species={};versions=set();missing_versions=0
# sequential tar streaming avoids repeatedly seeking through compressed archive
stash={}
with tarfile.open(root/'DG9_Raw_ELK_Evidence.tar.gz','r|gz') as t:
 for f in t:
  if not f.isfile() or '/' not in f.name:continue
  q,fn=f.name.rsplit('/',1)
  if q not in archived or fn not in ('metadata.json','INFO.OUT'):continue
  b=t.extractfile(f).read()
  if fn=='metadata.json':
   meta=json.loads(b);assert meta==archived[q];e=meta['execution'];elk=meta['elk'];env.add(json.dumps(meta['software_environment'],sort_keys=True));protocols.add(json.dumps(meta['protocol'],sort_keys=True))
   for el,h in elk['species_file_sha256'].items():species.setdefault(el,set()).add(h)
   stash.setdefault(q,{})['meta']=e;stash[q]['sha']=elk['binary_sha256']
  else:
   s=b.decode(errors='replace'); nums=[int(v) for v in re.findall(r'Loop number\s*:\s*(\d+)',s)];cpu=[float(v) for v in re.findall(r'Time \(CPU seconds\)\s*:\s*([0-9.]+)',s)];kv=re.search(r'Total number of k-points\s*:\s*(\d+)',s);gv=re.search(r'Number of G-vectors\s*:\s*(\d+)',s);ver=re.search(r'Elk code version\s+([\d.]+)',s)
   if ver:versions.add(ver.group(1))
   else:missing_versions+=1
   stash.setdefault(q,{})['diag']={'last_loop_header':max(nums,default=0),'cpu_reports':len(cpu),'cpu_first_increment_s':cpu[1]-cpu[0] if len(cpu)>=2 else np.nan,'cpu_last_s':cpu[-1] if cpu else np.nan,'irreducible_kpoints':int(kv.group(1)) if kv else np.nan,'g_vectors':int(gv.group(1)) if gv else np.nan}
assert set(stash)==set(x.point_id)
for z in x.itertuples():
 q=stash[z.point_id];e=q['meta'];assert (e['started_utc'],e['finished_utc'],e['hostname'],int(e['omp_num_threads']),e['timed_out'],e['return_code'],q['sha'])==(z.start,z.finish,z.host,z.threads,z.timeout,z.return_code,z.elk_sha256);assert abs(e['wall_time_seconds_measured_by_wrapper']-z.seconds)<1e-8
 raw.append({'point_id':z.point_id,**q['diag']})
x=x.merge(pd.DataFrame(raw),on='point_id',validate='one_to_one');x['start']=pd.to_datetime(x.start,utc=True);x['finish']=pd.to_datetime(x.finish,utc=True);x=x.sort_values('start').reset_index(drop=True);x['execution_index']=np.arange(1,len(x)+1);x['batch_index']=x.groupby('batch').cumcount()+1;x['material_index']=x.groupby('material_id').cumcount()+1;x['gap_before_s']=(x.start-x.finish.shift()).dt.total_seconds();x['timestamp_duration_s']=(x.finish-x.start).dt.total_seconds();x['F']=x.target.eq(0);x['U']=x.target.isna();x['S']=x.target.eq(1);x['non_success']=~x.S;x['wall_per_report_s']=x.seconds/x.cpu_reports.replace(0,np.nan) # descriptive, not per iteration measurement
assert x.groupby('material_id').size().eq(15).all(); orders=x.groupby('material_id').apply(lambda z:tuple(zip(z.kdist,z.R,z.eta)),include_groups=False);seq=orders.value_counts();blocks=x.material_id.ne(x.material_id.shift()).sum()
# batch, parameter and material summaries
summ=lambda g:g.agg(n=('point_id','size'),S=('S','sum'),F=('F','sum'),U=('U','sum'),timeouts=('timeout','sum'),hours=('seconds',lambda v:v.sum()/3600),median_wall_s=('seconds','median'),median_atoms=('primitive_natoms','median'),median_ir_k=('irreducible_kpoints','median'))
b=summ(x.groupby('batch'));b['materials']=x.groupby('batch').material_id.nunique();b['timeout_materials']=x[x.timeout].groupby('batch').material_id.nunique().reindex(b.index,fill_value=0);b['start']=x.groupby('batch').start.min();b['finish']=x.groupby('batch').finish.max();b.to_csv(out/'batch_summary.csv');summ(x.groupby(['R','kdist','eta'])).to_csv(out/'configuration_summary.csv');summ(x.groupby(['batch','R','kdist','eta'])).to_csv(out/'batch_configuration_summary.csv');ms=summ(x.groupby(['batch','material_id','formula','chemical_system','prototype_family']));ms.to_csv(out/'material_execution_summary.csv')
# pair interaction at k corners, including censoring bounds
z=x[x.R.isin([6,10])&x.kdist.isin([.06,.24])&x.eta.isin([1,1.4])].copy(); assert len(z)==672
pp=z.pivot(index=['material_id','chemical_system','batch','kdist'],columns=['R','eta'],values=['S','U','start','finish','execution_index']);
q=pd.DataFrame(index=pp.index).reset_index();
for R in [6,10]:
 for eta,l in [(1,'lo'),(1.4,'hi')]:
  for k in ['S','U','start','finish','execution_index']: q[f'{k}_{R}_{l}']=pp[(k,R,eta)].values
 q[f'gain_{R}']=q[f'S_{R}_hi'].astype(int)-q[f'S_{R}_lo'].astype(int)
 q[f'gap_{R}_s']=(pd.to_datetime(q[f'start_{R}_hi'],utc=True)-pd.to_datetime(q[f'finish_{R}_lo'],utc=True)).dt.total_seconds()
 q[f'adjacent_{R}']=q[f'execution_index_{R}_hi']-q[f'execution_index_{R}_lo']==1
q['I']=q.gain_10-q.gain_6;q['lower']=q.I-q.U_10_lo.astype(int)-q.U_6_hi.astype(int);q['upper']=q.I+q.U_10_hi.astype(int)+q.U_6_lo.astype(int);q['resolved']=~q[['U_10_lo','U_10_hi','U_6_lo','U_6_hi']].any(axis=1);q['timeout_material']=q.material_id.isin(x[x.timeout].material_id);q.to_csv(out/'paired_interactions.csv',index=False)
rng=np.random.default_rng(20261207)
def stat(label,d):
 g=d.groupby('chemical_system').I.agg(['sum','count']);w=rng.multinomial(len(g),np.ones(len(g))/len(g),size=4000);boot=(w@g['sum'].to_numpy())/(w@g['count'].to_numpy());rr=d[d.resolved];return {'subset':label,'pairs':len(d),'groups':len(g),'interaction_pp':100*d.I.mean(),'ci_low':100*np.quantile(boot,.025),'ci_high':100*np.quantile(boot,.975),'lower_bound_pp':100*d.lower.mean(),'upper_bound_pp':100*d.upper.mean(),'resolved_pairs':len(rr),'resolved_interaction_pp':100*rr.I.mean(),'gain_R6_pp':100*d.gain_6.mean(),'gain_R10_pp':100*d.gain_10.mean()}
ss=[stat('all',q),stat('development',q[q.batch!='D']),stat('independent',q[q.batch=='D'])]+[stat('batch_'+c,q[q.batch==c]) for c in 'ABCD']+[stat('omit_'+c,q[q.batch!=c]) for c in 'ABCD']+[stat('no_timeout_materials',q[~q.timeout_material]),stat('both_pair_gaps_le_60s',q[(q.gap_6_s<=60)&(q.gap_10_s<=60)])];pd.DataFrame(ss).to_csv(out/'interaction_sensitivity.csv',index=False)
# compare workload proxies descriptively: outcome-conditioned, no causal inference
work=x.groupby('timeout')[['primitive_natoms','mesh_full','irreducible_kpoints','g_vectors','cpu_reports','cpu_first_increment_s','seconds']].median();work.to_csv(out/'timeout_workload_medians.csv');x[x.timeout].to_csv(out/'timeout_details.csv',index=False);x.to_csv(out/'execution_audit.csv',index=False)
# material-level timeout counts versus descriptors (not independent config-level tests)
mt=x.groupby('material_id').agg(timeouts=('timeout','sum'),natoms=('primitive_natoms','first'),mean_kpoints=('irreducible_kpoints','mean'),mean_g_vectors=('g_vectors','mean'),median_first_cpu_increment=('cpu_first_increment_s','median')); mt.to_csv(out/'material_workload.csv'); corr={c:float(spearmanr(mt.timeouts,mt[c],nan_policy='omit').statistic) for c in mt.columns if c!='timeouts'}
# batch-specific timeouts and quarter by order, no inferential test of fixed order
x['order_quartile']=((x.batch_index-1)*4//315)+1;summ(x.groupby(['batch','order_quartile'])).to_csv(out/'order_quartiles.csv');summ(x.groupby('material_index')).to_csv(out/'within_material_order.csv');
report={'metadata_records':len(x),'recorded_hosts':x.host.unique().tolist(),'binary_hashes':x.elk_sha256.unique().tolist(),'threads':x.threads.unique().tolist(),'raw_versions':sorted(versions),'missing_version_headers':missing_versions,'environment_variants':len(env),'environment_records':[json.loads(v) for v in sorted(env)],'protocol_variants':len(protocols),'species_elements':len(species),'species_with_multiple_hashes':[el for el,h in species.items() if len(h)>1],'overlaps':int((x.gap_before_s<0).sum()),'max_timestamp_wall_difference_s':float((x.timestamp_duration_s-x.seconds).abs().max()),'material_blocks':int(blocks),'unique_material_orders':len(seq),'order_frequency':seq.tolist(),'adjacent_pairs':int(q.adjacent_6.sum()+q.adjacent_10.sum()),'pair_gap_median_s':float(pd.concat([q.gap_6_s,q.gap_10_s]).median()),'pair_gap_max_s':float(pd.concat([q.gap_6_s,q.gap_10_s]).max()),'timeouts':int(x.timeout.sum()),'timeout_materials':int(x[x.timeout].material_id.nunique()),'timeout_loop_header_range':[int(x[x.timeout].last_loop_header.min()),int(x[x.timeout].last_loop_header.max())],'timeout_cpu_reports_range':[int(x[x.timeout].cpu_reports.min()),int(x[x.timeout].cpu_reports.max())],'timeout_cpu_reports_median':float(x[x.timeout].cpu_reports.median()),'timeout_wall_range_s':[float(x[x.timeout].seconds.min()),float(x[x.timeout].seconds.max())],'timeout_hours':float(x[x.timeout].seconds.sum()/3600),'timeout_by_R':x[x.timeout].groupby('R').size().to_dict(),'timeout_by_kdist':x[x.timeout].groupby('kdist').size().to_dict(),'material_timeout_correlations_descriptive':corr,'sha256':{f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in ['DG6_execution_timing.csv','DG6_execution_metadata.json.gz','DG5_Final_Validation_Data.tar.gz','DG9_Raw_ELK_Evidence.tar.gz','DG10_4C/material_susceptibility.csv']}}
(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print(b.to_string());print(pd.DataFrame(ss).to_string(index=False));print(work.to_string());print(x.groupby(['batch','order_quartile']).timeout.sum().unstack().to_string());print(x[x.timeout][['batch','formula','R','kdist','eta','last_loop_header','cpu_reports']].to_string(index=False))
