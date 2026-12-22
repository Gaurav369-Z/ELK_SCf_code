#!/usr/bin/env python3
"""Freeze development-only models; generate outcome-blind Batch D predictions."""
import argparse, json, platform, itertools
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from scipy.special import expit
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits
from dg4_3_baselines import load,sha,save_json,threshold,C_GRID,N,prob_metrics,hard_metrics
from dg4_5g_safeguards import grid

def read(p): return json.loads(p.read_text())
def digest(p): return sha(p.read_bytes())
def fit(tr, fs, c, t, t0):
    ns=StandardScaler().fit(tr[N]); poly=PolynomialFeatures(2,include_bias=False).fit(ns.transform(tr[N])); n2=StandardScaler().fit(poly.transform(ns.transform(tr[N])))
    xn=n2.transform(poly.transform(ns.transform(tr[N])))
    x=tr[fs].to_numpy(); mean=x.mean(0); std=x.std(0); floor=.001*np.maximum(1,np.abs(mean)); near=std<=floor; scale=np.where(std==0,1,std)
    x=np.clip((x-mean)/scale,-5,5);x[:,near]=0
    lr=LogisticRegression(C=c,max_iter=5000,solver='lbfgs').fit(np.column_stack([xn,x]),tr.y)
    assert lr.classes_.tolist()==[0,1] and int(lr.n_iter_[0])<5000
    table=tr.groupby(N).y.agg(['sum','count'])
    return {'features_numerical':N,'features_material':fs,'C':c,'numerical_mean':ns.mean_.tolist(),'numerical_scale':ns.scale_.tolist(),'polynomial_powers':poly.powers_.tolist(),'polynomial_mean':n2.mean_.tolist(),'polynomial_scale':n2.scale_.tolist(),'material_mean':mean.tolist(),'material_std':std.tolist(),'material_floor':floor.tolist(),'material_scale':scale.tolist(),'near_constant':near.tolist(),'clip':5.,'domain_z':5.,'seen_prototypes':sorted(tr.prototype_family.unique()),'coefficient':lr.coef_[0].tolist(),'intercept':float(lr.intercept_[0]),'guard_threshold':t,'B3_threshold':t0,'B3_table':[{'configuration':list(k),'failures':int(r['sum']),'count':int(r['count']),'p':float((r['sum']+1)/(r['count']+2))} for k,r in table.iterrows()]}

def predict(model, te):
    n=te[model['features_numerical']].to_numpy(float); z=(n-model['numerical_mean'])/model['numerical_scale']; powers=np.asarray(model['polynomial_powers']); zn=np.prod(z[:,None,:]**powers[None,:,:],axis=2); zn=(zn-model['polynomial_mean'])/model['polynomial_scale']
    v=te[model['features_material']].to_numpy(float); delta=v-model['material_mean']; far=np.abs(delta)>model['domain_z']*np.maximum(model['material_std'],model['material_floor']); novel=~te.prototype_family.isin(model['seen_prototypes']).to_numpy(); fallback=novel|far.any(1)
    x=np.clip(delta/model['material_scale'],-model['clip'],model['clip']);x[:,np.asarray(model['near_constant'],bool)]=0
    guard=expit(np.column_stack([zn,x])@np.asarray(model['coefficient'])+model['intercept']); lookup={tuple(r['configuration']):r['p'] for r in model['B3_table']};base=np.array([lookup[tuple(r)] for r in n]);t=np.where(fallback,model['B3_threshold'],model['guard_threshold']); p=np.where(fallback,base,guard)
    return pd.DataFrame({'guard_p':guard,'B3_p':base,'route_p':p,'fallback':fallback,'novel_prototype':novel,'far_features':[';'.join(f for f,b in zip(model['features_material'],row) if b) for row in far],'threshold':t,'risk_flag':(p>=t).astype(int),'B3_risk_flag':(base>=model['B3_threshold']).astype(int),'guard_risk_flag':(guard>=model['guard_threshold']).astype(int)})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('source',type=Path);ap.add_argument('baseline',type=Path);ap.add_argument('safeguard',type=Path);ap.add_argument('audit',type=Path);ap.add_argument('manifests',type=Path);ap.add_argument('--output-dir',required=True,type=Path);q=ap.parse_args();o=q.output_dir;o.mkdir(parents=True,exist_ok=True)
    a,l,m=load(q.source); audit=read(q.audit);assert audit['audit_status']=='PASS' and audit['registry_sha256']==m['source_registry_sha256']; br=read(q.baseline/'DG4_3_baseline_report.json');sr=read(q.safeguard/'DG4_5G_report.json');rr=read(q.safeguard/'DG4_5G_route_policy_report.json');assert m['output_sha256']==br['source_hashes']==sr['source_hashes'];assert sr['status']=='PASS'
    for name,h in br['output_sha256'].items(): assert digest(q.baseline/name)==h,name
    for name,h in sr['output_sha256'].items(): assert digest(q.safeguard/name)==h,name
    for target in ['scientific','operational']:
        for scheme in ['group','prototype']:
            assert digest(q.safeguard/f'{target}_{scheme}_route_oof.csv')==rr['targets'][target][scheme]['output_sha256']
    folds=read(q.baseline/'DG4_3_group_splits.json')['folds'];blocks=m['feature_blocks']; C,S=blocks['C'],blocks['S'];models={};report={}
    for target,d,fs in [('scientific',l,C+S),('operational',a,S)]:
        d=d.copy().reset_index(drop=True);d['y']=(d.target_scf_failure if target=='scientific' else 1-d.target_operational_success).astype(int);p0=np.full(len(d),np.nan);pp={c:np.full(len(d),np.nan) for c in C_GRID}
        for f in folds:
            tr=d.chemical_system.isin(f['train_groups']);te=d.chemical_system.isin(f['test_groups']);assert (tr|te).all() and not (tr&te).any() and np.isnan(p0[te]).all();base,vals,*_=grid(d[tr],d[te],fs);p0[te]=base
            for c in C_GRID:pp[c][te]=vals['guard',c]
        assert np.isfinite(p0).all() and all(np.isfinite(v).all() for v in pp.values()); y=d.y.to_numpy();loss={c:float(log_loss(y,p,labels=[0,1])) for c,p in pp.items()};c=min(C_GRID,key=lambda c:loss[c]);t=threshold(y,pp[c]);t0=threshold(y,p0);model=fit(d,fs,c,t,t0);models[target]=model
        # independently verify portable inference against existing DG4.5G implementation
        test=predict(model,d); b,v,mask,*_=grid(d,d,fs);assert np.allclose(test.guard_p,v['guard',c],rtol=1e-10,atol=1e-12) and np.allclose(test.B3_p,b) and np.array_equal(test.fallback,mask)
        report[target]={'training_rows':len(d),'training_positive':int(y.sum()),'selected_C':c,'guard_threshold':t,'B3_threshold':t0,'near_constant_features':[f for f,b in zip(fs,model['near_constant']) if b],'selection_cv_logloss':{str(k):v for k,v in loss.items()},'threshold_selection_guard_metrics':hard_metrics(y,pp[c]>=t),'threshold_selection_B3_metrics':hard_metrics(y,p0>=t0),'note':'These full-development cross-fitted predictions tune C and thresholds; not new unbiased validation estimates.'}
    # write model before constructing holdout input; no holdout labels or RMT data
    model_file=o/'DG4_6_frozen_models.json';save_json(model_file,{'schema':'DG4_6_v1','positive_class':{'scientific':'confirmed SCF failure conditional on resolved label','operational':'recorded non-success including unresolved'},'models':models})
    manifests={}
    for b in 'ABCD':
        path=q.manifests/f'DG2R_batch_{b}.json';assert digest(path)==audit['batch_manifest_sha256'][b];manifests[b]=read(path)
    assert set(a.material_id)=={r['mc3d_id'] for b in 'ABC' for r in manifests[b]};hold=manifests['D'];assert len(hold)==21 and len({x['chemical_system'] for x in hold})==21;assert not set(a.chemical_system)&{x['chemical_system'] for x in hold};assert not set(a.structure_hash)&{x['structure_hash'] for x in hold}
    design=sorted(set(tuple(x) for x in a[N].to_numpy()));assert len(design)==15;rows=[]
    for m0 in hold:
        for k,r,e in design:
            mid=m0['mc3d_id'];rows.append({'point_id':f'{mid}__k{k:.6f}__R{r:.6f}__eta{e:.6f}','material_id':mid,'chemical_system':m0['chemical_system'],'prototype_family':m0['prototype_family'],'formula':m0['standardized_formula'],'structure_hash':m0['structure_hash'],'source_sha256':m0['source_sha256'],**dict(zip(N,[k,r,e])),**{f:float(m0[f]) for f in C+S}})
    te=pd.DataFrame(rows);assert len(te)==315 and te.point_id.is_unique and np.isfinite(te[N+C+S]).all().all();pred=te[['point_id','material_id','chemical_system','prototype_family','formula','structure_hash','source_sha256']+N].copy(); routing={}
    for target,model in models.items():
        v=predict(model,te);assert np.isfinite(v[['guard_p','B3_p','route_p']]).all().all();pred=pd.concat([pred,v.add_prefix(target+'_')],axis=1);routing[target]={'fallback_materials':sorted(te.loc[v.fallback,'material_id'].unique()),'fallback_points':int(v.fallback.sum()),'risk_flags':int(v.risk_flag.sum()),'B3_risk_flags':int(v.B3_risk_flag.sum())}
    pred.to_csv(o/'DG4_6_Batch_D_frozen_predictions.csv',index=False,float_format='%.17g');te.to_csv(o/'DG4_6_Batch_D_features.csv',index=False,float_format='%.17g')
    freeze={'stage':'DG4_6','status':'MODEL_FROZEN_HISTORY_GATE_PENDING','versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},'source_hashes':m['output_sha256'],'registry_sha256':audit['registry_sha256'],'batch_manifest_sha256':audit['batch_manifest_sha256'],'source_reports':{'DG4_3':digest(q.baseline/'DG4_3_baseline_report.json'),'DG4_5G':digest(q.safeguard/'DG4_5G_report.json'),'route':digest(q.safeguard/'DG4_5G_route_policy_report.json'),'splits':digest(q.baseline/'DG4_3_group_splits.json'),'DG3_4A':digest(q.audit)},'fit':report,'holdout_feature_only':True,'holdout_outcomes_used':False,'holdout_routing':routing,'new_elk_executions':0,'output_sha256':{n:digest(o/n) for n in ['DG4_6_frozen_models.json','DG4_6_Batch_D_frozen_predictions.csv','DG4_6_Batch_D_features.csv']},'code_sha256':{n:digest(Path(__file__).parent/n) for n in ['dg4_6_freeze.py','dg4_3_baselines.py','dg4_5g_safeguards.py']}}
    save_json(o/'DG4_6_freeze_manifest.json',freeze);print(json.dumps(freeze,indent=2));print('DG4_6_MODEL_FREEZE = PASS; HISTORY_GATE = PENDING')
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
