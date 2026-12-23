import tarfile, json, re, hashlib, pathlib, collections, csv
import numpy as np
import pandas as pd
import argparse
parser=argparse.ArgumentParser(); parser.add_argument('--input-dir',type=pathlib.Path,default=pathlib.Path.cwd()); parser.add_argument('--output-dir',type=pathlib.Path,default=pathlib.Path('DG10_2_analysis')); args=parser.parse_args()
P=args.input_dir; O=args.output_dir; O.mkdir(parents=True,exist_ok=True)
with tarfile.open(P/'DG5_Final_Validation_Data.tar.gz') as t:
    registry=json.load(t.extractfile('elk_dataset/dataset.json')); hold={x['mc3d_id'] for x in json.load(t.extractfile('production_collection_v2/selection_package/DG2R_batch_D.json'))}
audit=json.load(open(P/'DG9_raw_audit_report.json')); auditrows={x['point_id']:x for x in audit['point_results']}; rows={x['point_id']:x for x in registry if x['point_id'] in auditrows}; assert len(rows)==1260
assert all(r['binary_target']==auditrows[k]['label'] for k,r in rows.items())
# Only inspect canonical matched factorial-corner R=10 pairs; R=6 comparison also retained.
keys={k for k,r in rows.items() if r['rgkmax'] in (6,10) and r['kdist_invA'] in (.06,.24) and r['eta_G'] in (1,1.4)}
raw={k:{} for k in keys}
with tarfile.open(P/'DG9_Raw_ELK_Evidence.tar.gz','r|gz') as t:
    for m in t:
        k,_,f=m.name.partition('/')
        if k in keys and f in ('INFO.OUT','DTOTENERGY.OUT','RMSDVS.OUT','elk.in'):
            raw[k][f]=t.extractfile(m).read().decode('utf-8',errors='replace')
assert all(len(r)==4 for r in raw.values())
# Verify scalar files against the explicit convergence diagnostic values in INFO.OUT.
# Scalar files contain one value per line, with no iteration index; first completed loop with both residuals is often loop 2.
num=r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?)'
def values(s):return np.array([float(x.replace('D','E').replace('d','e')) for x in s.split()],float)
def from_info(s):
    # Find printed loop index and both convergence measures within each loop block.
    blocks=re.split(r'Loop number\s*:\s*(\d+)',s)
    out=[]
    for i in range(1,len(blocks),2):
        a=re.search(r'RMS change in Kohn-Sham potential \(target\)\s*:\s*'+num,blocks[i+1]); b=re.search(r'Absolute change in total energy \(target\)\s*:\s*'+num,blocks[i+1]);
        if a and b:out.append((int(blocks[i]),float(a[1].replace('D','E')),float(b[1].replace('D','E'))))
    return out
traces={}; issues=[]
for k in sorted(keys):
    x=raw[k]; a=values(x['RMSDVS.OUT']); b=values(x['DTOTENERGY.OUT']); info=from_info(x['INFO.OUT']); good=(len(a)==len(b)==len(info) and np.allclose(a,[z[1] for z in info],rtol=1e-8,atol=0,equal_nan=True) and np.allclose(b,[z[2] for z in info],rtol=1e-8,atol=0,equal_nan=True))
    if not good:issues.append([k,len(a),len(b),len(info)])
    traces[k]={int(z[0]):(z[1],z[2]) for z in info}
print('scalar vs INFO mismatches',len(issues),issues[:8]); print('first loop indices',collections.Counter(min(v) if v else None for v in traces.values()))
# matched inputs after removing ONLY gmaxvr value
pairs=[]; series=[]
tags=['CHARGE_NORMALIZATION_FAILURE','LINEARISATION_ENERGY_FAILURE','INSUFFICIENT_EMPTY_STATES_WARNING','RDIRAC_FAILURE','SCF_DIVERGENCE_INDICATOR']
def without_gmaxvr(s):return re.sub(r'(?m)^(gmaxvr\s*\n)[^\n]+',r'\1<cutoff>',s)
for k in sorted(keys):
    l=rows[k]
    if l['eta_G']!=1:continue
    h=k.replace('eta1.000000','eta1.400000'); assert h in keys
    r=rows[h]; assert l['structure_hash']==r['structure_hash'] and l['ngridk']==r['ngridk'] and l['gkmax_inv_bohr']==r['gkmax_inv_bohr']
    assert without_gmaxvr(raw[k]['elk.in'])==without_gmaxvr(raw[h]['elk.in']),k
    a,b=traces[k],traces[h]; outcome=lambda q:{0:'F',1:'S',None:'U'}[q['binary_target']]
    rec=dict(material_id=l['material_id'],formula=l['formula'],chemical_system='-'.join(sorted(l['elements'])),cohort='independent' if l['material_id'] in hold else 'development',rgkmax=l['rgkmax'],kdist=l['kdist_invA'],low_id=k,high_id=h,transition=outcome(l)+'→'+outcome(r),low_n=len(a),high_n=len(b),low_loops=l['scf_loops'],high_loops=r['scf_loops'])
    for q,pid in [('low',k),('high',h)]:
        info=raw[pid]['INFO.OUT']; m=re.search(r'Number of G-vectors\s*:\s*(\d+)',info); rec[q+'_g_vectors']=int(m[1]) if m else None
    for tag in tags:
        rec['low_'+tag]=int(tag in auditrows[k]['diagnostic_tags']);rec['high_'+tag]=int(tag in auditrows[h]['diagnostic_tags'])
    # use exact loop indices; no padding and no interpolation
    for j in [2,3,5,10,20,50]:
        for n,i in [('potential',0),('energy_change',1)]:
            u=a.get(j,(np.nan,np.nan))[i]; v=b.get(j,(np.nan,np.nan))[i]
            rec[f'low_{n}_{j}']=u;rec[f'high_{n}_{j}']=v
            rec[f'logratio_{n}_{j}']=float(np.log10(v/u)) if np.isfinite(u) and np.isfinite(v) and u>0 and v>0 else np.nan
    for q,s in [('low',a),('high',b)]:
        for j,(rms,de) in s.items():series.append(dict(point_id=k if q=='low' else h,material_id=l['material_id'],cohort=rec['cohort'],rgkmax=l['rgkmax'],kdist=l['kdist_invA'],eta=1 if q=='low' else 1.4,transition=rec['transition'],loop=j,potential_rms=rms,energy_change_ha=de))
    pairs.append(rec)
df=pd.DataFrame(pairs); sf=pd.DataFrame(series);df.to_csv(O/'matched_pairs.csv',index=False);sf.to_csv(O/'scalar_trajectories.csv',index=False)
print('G-vector count ratio summary', (df.high_g_vectors/df.low_g_vectors).describe().to_dict())
print('pairs',df.groupby(['rgkmax','cohort','transition']).size().to_string())
def summarize(g):
    result={'pairs':len(g),'materials':g.material_id.nunique(),'chemical_systems':g.chemical_system.nunique(),'low_median_loops':float(g.low_loops.median()),'high_median_loops':float(g.high_loops.median()),'diagnostic_counts':{tag:[int(g['low_'+tag].sum()),int(g['high_'+tag].sum())] for tag in tags},'residuals':{}}
    for j in (2,3,5,10,20,50):
        for name in ('potential','energy_change'):
            v=g[f'logratio_{name}_{j}'].dropna(); result['residuals'][f'{name}_{j}']={'n':len(v),'median_log10_high_over_low':float(v.median()) if len(v) else None,'lower_high_count':int((v<0).sum()),'equal_count':int((v==0).sum())}
    return result
summary={f'R{int(R)}_{c}_{tr}':summarize(g) for (R,c,tr),g in df.groupby(['rgkmax','cohort','transition'])}; summary.update({f'R{int(R)}_all_{tr}':summarize(g) for (R,tr),g in df.groupby(['rgkmax','transition'])}); summary.update({f'R{int(R)}_{c}_all':summarize(g) for (R,c),g in df.groupby(['rgkmax','cohort'])});
report={'raw_sha256':hashlib.sha256((P/'DG9_Raw_ELK_Evidence.tar.gz').read_bytes()).hexdigest(),'input_pairs_identical_except_gmaxvr':len(df),'scalar_info_mismatches':issues,'g_vector_ratio':(df.high_g_vectors/df.low_g_vectors).describe().to_dict(),'summary':summary,'note':'Post-hoc descriptive analysis; exact INFO loop indices, no carry-forward, no causal inference; ratios restricted to paired finite positive values; later timepoints subject to attrition.'}
(O/'trajectory_report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
for k in ['R10_development_F→S','R10_independent_F→S','R10_all_F→S','R10_all_F→F','R10_all_S→S','R10_all_S→F','R10_development_all','R10_independent_all']:
    print(k,summary[k])
