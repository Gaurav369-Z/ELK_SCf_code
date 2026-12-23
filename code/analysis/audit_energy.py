from pathlib import Path
import tarfile,json,hashlib,re,itertools
import pandas as pd, numpy as np
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]; OUT=Path(__file__).resolve().parent
HA_MEV=27211.386245988
with tarfile.open(ROOT/'DG5_Final_Validation_Data.tar.gz') as t: registry={r['point_id']:r for r in json.load(t.extractfile('elk_dataset/dataset.json'))}
timing=pd.read_csv(ROOT/'DG6_execution_timing.csv').set_index('point_id')
raw={}
with tarfile.open(ROOT/'DG9_Raw_ELK_Evidence.tar.gz','r|gz') as t:
 for m in t:
  if m.isfile() and m.name.count('/')==1:
   point,f=m.name.split('/')
   if f in ['INFO.OUT','TOTENERGY.OUT','DTOTENERGY.OUT','RMSDVS.OUT','metadata.json','elk.in']:
    raw.setdefault(point,{})[f]=t.extractfile(m).read().decode(errors='replace')
assert len(raw)==1260 and set(raw)==set(timing.index)
rows=[]; inputs={}; metas={}
for p,a in raw.items():
 r=registry[p]; meta=json.loads(a['metadata.json']); metas[p]=meta
 info=a['INFO.OUT']; inputs[p]=a['elk.in']
 succ=r['scientific_label']=='SCF_SUCCESS'; clean=succ and r['raw_status']=='SUCCESS_CLEAN'
 e=[float(x) for x in a['TOTENERGY.OUT'].split()]; de=[float(x) for x in a['DTOTENERGY.OUT'].split()]; dv=[float(x) for x in a['RMSDVS.OUT'].split()]
 ie=re.findall(r'^\s*total energy\s*:\s*([-+\d.Ee]+)',info,re.M)
 last=e[-1] if e else None
 if succ:
  assert meta['execution']['return_code']==0 and not meta['execution']['timed_out'] and 'Convergence targets achieved' in info
  assert r['energy_valid'] and np.isfinite(last) and abs(last-r['energy_hartree'])<1e-8 and abs(last-float(ie[-1]))<1e-8, p
  assert de[-1]<=1e-6 and dv[-1]<=1e-7,p
  assert r['parameter_execution_gate']=='PASS'
 else: assert not r['energy_valid']
 rows.append(dict(point_id=p,material_id=r['material_id'],formula=r['formula'],chemical_system='-'.join(sorted(r['elements'])),batch=timing.loc[p,'batch'],structure_hash=r['structure_hash'],natoms=r['natoms'],kdist=r['kdist_invA'],R=r['rgkmax'],eta=r['eta_G'],mesh='x'.join(map(str,r['ngridk'])),label=r['scientific_label'] or 'UNRESOLVED',clean=clean,success=succ,energy_Ha=last if succ else None,last_dE=de[-1] if de else None,last_dV=dv[-1] if dv else None,gkmax=r['gkmax_inv_bohr'],gmaxvr=r['gmaxvr_inv_bohr']))
df=pd.DataFrame(rows).sort_values('point_id'); df.to_csv(OUT/'canonical_energy_audit.csv',index=False)
def stripped(p,keys):
 lines=inputs[p].splitlines(); return '\n'.join(l for i,l in enumerate(lines) if l.strip() not in keys and not(i and lines[i-1].strip() in keys))
comparisons=[]
for mid,g in df.groupby('material_id'):
 assert len(g)==15 and g.structure_hash.nunique()==1 and g.natoms.nunique()==1
 for a,b in itertools.combinations(g.to_dict('records'),2):
  dif=[k for k in ['kdist','R','eta'] if a[k]!=b[k]]
  if len(dif)!=1: continue
  f=dif[0]
  if a[f]>b[f]:a,b=b,a
  keys={'kdist':{'ngridk'},'R':{'rgkmax','gmaxvr'},'eta':{'gmaxvr'}}[f]
  assert stripped(a['point_id'],keys)==stripped(b['point_id'],keys),(a['point_id'],b['point_id'],keys)
  ma,mb=metas[a['point_id']],metas[b['point_id']];assert ma['elk']['species_file_sha256']==mb['elk']['species_file_sha256'] and ma['elk']['binary_sha256']==mb['elk']['binary_sha256']
  valid=a['success'] and b['success']; clean=a['clean'] and b['clean']; delta=(b['energy_Ha']-a['energy_Ha'])*HA_MEV/a['natoms'] if valid else None
  comparisons.append(dict(material_id=mid,formula=a['formula'],chemical_system=a['chemical_system'],batch=a['batch'],factor=f,low=a[f],high=b[f],fixed_kdist=a['kdist'] if f!='kdist' else None,fixed_R=a['R'] if f!='R' else None,fixed_eta=a['eta'] if f!='eta' else None,low_id=a['point_id'],high_id=b['point_id'],low_status=a['label'],high_status=b['label'],both_success=valid,both_clean=clean,signed_meV_atom=delta,abs_meV_atom=abs(delta) if valid else None))
c=pd.DataFrame(comparisons);c.to_csv(OUT/'matched_energy_comparisons.csv',index=False)
def stats(g):
 z=g.abs_meV_atom.dropna();return dict(n=len(z),materials=g.loc[z.index,'material_id'].nunique(),median=float(z.median()) if len(z) else None,p90=float(z.quantile(.9)) if len(z) else None,max=float(z.max()) if len(z) else None,within_1=int((z<=1).sum()),within_5=int((z<=5).sum()),within_10=int((z<=10).sum()))
summ=[]
for keys,g in c.groupby(['factor','low','high'],dropna=False):
 for mode in ['all_success','clean_only']:
  z=g if mode=='all_success' else g[g.both_clean];summ.append(dict(factor=keys[0],low=keys[1],high=keys[2],mode=mode,possible=len(g),**stats(z)))
for keys,g in c.groupby(['factor','low','high','fixed_kdist','fixed_R','fixed_eta'],dropna=False):
 for mode in ['all_success','clean_only']:
  z=g if mode=='all_success' else g[g.both_clean];summ.append(dict(factor=keys[0],low=keys[1],high=keys[2],fixed_kdist=keys[3],fixed_R=keys[4],fixed_eta=keys[5],mode=mode,possible=len(g),**stats(z)))
pd.DataFrame(summ).to_csv(OUT/'contrast_summary.csv',index=False)
# recovered runs: compare high eta energy only to successful finer k mesh at fixed R and eta, never to failed partner
pairs=pd.read_csv(ROOT/'DG10_2_analysis/matched_pairs.csv');recover=pairs[(pairs.rgkmax==10)&(pairs.transition=='F→S')].copy(); assert len(recover)==87
lookup=df.set_index(['material_id','kdist','R','eta']);out=[]
for _,p in recover.iterrows():
 a=lookup.loc[(p.material_id,p.kdist,10.,1.4)]; other_k=.06 if p.kdist==.24 else .24; b=lookup.loc[(p.material_id,other_k,10.,1.4)]
 val=bool(a.success and b.success); clean=bool(a.clean and b.clean)
 out.append(dict(material_id=p.material_id,formula=p.formula,cohort=p.cohort,recovered_id=p.high_id,recovered_kdist=p.kdist,comparison_id=b.point_id,comparison_kdist=other_k,comparison_status=b.label,both_success=val,both_clean=clean,abs_meV_atom=abs(a.energy_Ha-b.energy_Ha)*HA_MEV/a.natoms if val else None))
rec=pd.DataFrame(out);rec.to_csv(OUT/'recovered_kmesh_sensitivity.csv',index=False)
# highest-resolution corner coverage
fine=df[(df.kdist==.06)&(df.R==10)&(df.eta==1.4)]
# reference overlap records with historical metadata: NOT certified, no raw markers supplied here
hist=json.load(open(ROOT/'DG2R_historical_reuse_discovery.json')); hr=[]
for mid,vs in hist['historical_candidates'].items():
 for v in vs:
  m=v['metadata']; pp=m.get('parameter_point',{}); rr=m.get('parsed_result',{}); ee=m.get('execution',{}); ss=m.get('primitive_standard',{}); ref=m.get('f2_stage1_point',{}); can=df[df.material_id==mid].iloc[0]
  hr.append(dict(material_id=mid,formula=can.formula,kdist=pp.get('requested_kdist_inv_angstrom'),R=pp.get('rgkmax_candidate'),eta=ref.get('eta_G_requested'),raw_status=rr.get('status'),marker_metadata=rr.get('stop_marker_present'),return_code=ee.get('return_code'),energy_Ha=rr.get('total_energy_hartree_per_cell'),structure_match=ss.get('structure_sha256')==can.structure_hash,metadata_path=v['metadata_path'],certified_reference=False))
h=pd.DataFrame(hr);h.to_csv(OUT/'historical_reference_inventory.csv',index=False)
report={'canonical_counts':{'total':len(df),'success':int(df.success.sum()),'clean':int(df.clean.sum()),'warnings':int((df.success&~df.clean).sum()),'excluded':int((~df.success).sum())},'fine_corner':{'total':len(fine),'success':int(fine.success.sum()),'clean':int(fine.clean.sum())},'contrasts':{'total':len(c),'both_success':int(c.both_success.sum()),'both_clean':int(c.both_clean.sum())},'recovered':{'n':len(rec),'unique_materials':rec.material_id.nunique(),'both_success':stats(rec[rec.both_success]),'both_clean':stats(rec[rec.both_clean]),'coarse_recovered_fine_success':stats(rec[(rec.recovered_kdist==.24)&rec.both_success]),'coarse_recovered_fine_clean':stats(rec[(rec.recovered_kdist==.24)&rec.both_clean])},'historical':{'n':len(h),'higher_R':int((h.R>10).sum()),'marker_true':int((h.marker_metadata==True).sum()),'certified':0},'scope':'Same-structure local sensitivity, not reference accuracy. Recovery subset retrospective; duplicate k-pairs possible. No simulation or training.'}
(OUT/'energy_audit_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print(pd.DataFrame(summ).iloc[:18].to_string(index=False))
