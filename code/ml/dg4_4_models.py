#!/usr/bin/env python3
"""Nested grouped model ablation using the frozen numerical-baseline splits. No holdout data used."""
import argparse,json,platform
from pathlib import Path
import numpy as np,pandas as pd,sklearn
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score,log_loss
from joblib import Parallel,delayed
from threadpoolctl import threadpool_limits
from dg4_3_baselines import load, hard_metrics, prob_metrics, threshold, save_json,sha
SEED=20261207
GRID={'LR':[.01,.1,1.,10.,100.], 'RF':[(3,5),(None,10)], 'HGB':[(3,15),(7,20)]}
ALG=list(GRID)
def make_model(alg,h,features,N):
    if alg=='LR':
        num=[features.index(x) for x in N if x in features]; other=[i for i in range(len(features)) if i not in num]; transforms=[]
        if num: transforms.append(('num',make_pipeline(StandardScaler(),PolynomialFeatures(2,include_bias=False)),num))
        if other: transforms.append(('mat','passthrough',other))
        return make_pipeline(ColumnTransformer(transforms),StandardScaler(),LogisticRegression(C=h,max_iter=5000,solver='lbfgs'))
    if alg=='RF': return RandomForestClassifier(n_estimators=48,max_depth=h[0],min_samples_leaf=h[1],max_features='sqrt',random_state=SEED,n_jobs=1)
    return HistGradientBoostingClassifier(max_iter=50,learning_rate=.08,max_leaf_nodes=h[0],min_samples_leaf=h[1],l2_regularization=1.,early_stopping=False,random_state=SEED)
def task(d,folds,target,block,features,N):
    with threadpool_limits(limits=1):
        x=d[features].to_numpy(); y=d.y.to_numpy(); g=d.chemical_system.to_numpy()
        out={a:{'p':np.full(len(d),np.nan),'default':np.full(len(d),-1),'recall90':np.full(len(d),-1)} for a in ALG+['SEL']}; details=[]
        for fold in folds:
            tr=np.flatnonzero(np.isin(g,fold['train_groups'])); te=np.flatnonzero(np.isin(g,fold['test_groups']))
            assert not set(g[tr])&set(g[te]) and len(tr)+len(te)==len(d) and len(set(y[tr]))==len(set(y[te]))==2
            inner=[]
            for tg,vg in fold['inner']:
                a=np.flatnonzero(np.isin(g[tr],tg)); b=np.flatnonzero(np.isin(g[tr],vg))
                assert not set(g[tr[a]])&set(g[tr[b]]) and len(a)+len(b)==len(tr) and len(set(y[tr[a]]))==len(set(y[tr[b]]))==2
                inner.append((a,b))
            detail={'fold':fold['fold'],'algorithms':{}}
            for alg in ALG:
                candidates=[]
                for h in GRID[alg]:
                    pp=np.full(len(tr),np.nan)
                    for a,b in inner:
                        assert np.isnan(pp[b]).all()
                        pp[b]=make_model(alg,h,features,N).fit(x[tr[a]],y[tr[a]]).predict_proba(x[tr[b]])[:,1]
                    assert np.isfinite(pp).all()
                    candidates.append((float(log_loss(y[tr],pp,labels=[0,1])),h,pp))
                loss,h,pp=min(candidates,key=lambda v:v[0]); t=threshold(y[tr],pp)
                p=make_model(alg,h,features,N).fit(x[tr],y[tr]).predict_proba(x[te])[:,1]
                out[alg]['p'][te]=p; out[alg]['default'][te]=p>=.5; out[alg]['recall90'][te]=p>=t
                detail['algorithms'][alg]={'params':h,'inner_log_loss':loss,'grid_losses':[v[0] for v in candidates],'threshold':t,'inner_policy':hard_metrics(y[tr],pp>=t)}
            best=min(ALG,key=lambda a:detail['algorithms'][a]['inner_log_loss']); detail['selected_algorithm']=best
            for key in out['SEL']: out['SEL'][key][te]=out[best][key][te]
            details.append(detail)
        assert all(np.isfinite(v['p']).all() and (v['recall90']>=0).all() for v in out.values())
        print(target,block,'complete',flush=True)
        return block,out,details
def summary(y,p,d,h):return {'probability':prob_metrics(y,p),'default':hard_metrics(y,d),'recall90':hard_metrics(y,h)}
def compare(out,pairs,reps=4000):
    y=out.y.to_numpy(); gs,idx=np.unique(out.chemical_system,return_inverse=True)
    names=sorted(set(x for pair in pairs for x in pair)); p={n:out[n+'_p'].to_numpy() for n in names}; h={n:out[n+'_recall90'].to_numpy() for n in names}
    def calc(w):
        good=w>0; z=y[good]; v=w[good]; pos=(z==1); neg=~pos
        return {n:np.array([average_precision_score(z,p[n][good],sample_weight=v),np.average((z-p[n][good])**2,weights=v),np.average(h[n][good][pos],weights=v[pos]),np.average(h[n][good][neg],weights=v[neg])]) for n in names}
    full=calc(np.ones(len(y))); draws={a+'-'+b:[] for a,b in pairs}; rng=np.random.default_rng(SEED+44)
    for w in rng.multinomial(len(gs),np.full(len(gs),1/len(gs)),size=reps):
        sw=w[idx]
        if len(np.unique(y[sw>0]))!=2:continue
        v=calc(sw)
        for a,b in pairs:draws[a+'-'+b].append(v[a]-v[b])
    return {a+'-'+b:{k:{'difference':float((full[a]-full[b])[i]),'95_percentile_interval':np.quantile(np.array(draws[a+'-'+b])[:,i],[.025,.975]).tolist()} for i,k in enumerate(['AP','Brier','recall','FPR'])} for a,b in pairs}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('source',type=Path);ap.add_argument('baseline',type=Path);ap.add_argument('--output-dir',type=Path,required=True);ap.add_argument('--jobs',type=int,default=4);args=ap.parse_args()
    a,l,m=load(args.source); base=args.baseline; dest=args.output_dir;dest.mkdir(parents=True,exist_ok=True)
    br=json.loads((base/'DG4_3_baseline_report.json').read_text()); assert br['source_hashes']==m['output_sha256']
    for name,digest in br['output_sha256'].items():assert sha((base/name).read_bytes())==digest,name
    folds=json.loads((base/'DG4_3_group_splits.json').read_text())['folds']; blocks=m['feature_blocks'];N,C,S,P=[blocks[k] for k in 'NCSP']; K=[x for x in P if x.startswith('kmesh_')];R=[x for x in P if x not in K]
    sets={'M2':N,'M3':C+S,'M4':N+C,'M5':N+S,'M6':N+C+S,'M6K':N+C+S+K,'M7':N+C+S+K+R}
    assert np.isfinite(a[N+C+S+K+R].to_numpy()).all()
    report={'stage':'DG4_4','source_hashes':m['output_sha256'],'baseline_hashes':br['output_sha256'],'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__},'feature_sets':sets,'grid':GRID,'method':{'outer_inner':'frozen DG4.3 chemical system nested 5x5','selection':'minimum pooled inner OOF log loss for hyperparameters and SEL learner; ties by listed order','LR':'degree 2 numerical terms only, material features additive, train-only scaling','RF':'48 trees; max_features sqrt; grid (max_depth,min_samples_leaf)','HGB':'50 iterations, learning rate .08, l2 1, no early stopping; grid (max_leaf_nodes,min_samples_leaf)','high_recall':'same DG4.3 threshold policy, precision max subject to inner recall>=.90','bootstrap':'4000 fixed OOF cluster resamples, exploratory pointwise intervals, no training refit'},'targets':{}}
    for target,d in [('scientific',l),('operational',a)]:
        d=d.copy().reset_index(drop=True); d['y']=(d.target_scf_failure if target=='scientific' else 1-d.target_operational_success).astype(int)
        out=pd.read_csv(base/f'DG4_3_{target}_oof.csv').set_index('point_id').loc[d.point_id].reset_index(); assert np.array_equal(out.y,d.y) and np.array_equal(out.chemical_system,d.chemical_system)
        for f in folds: assert set(out.loc[out.outer_fold==f['fold'],'chemical_system'])==set(f['test_groups'])
        results=Parallel(n_jobs=args.jobs)(delayed(task)(d,folds,target,b,fs,N) for b,fs in sets.items()); res={}; details={}
        for b,vals,detail in results:
            details[b]=detail
            for alg,v in vals.items():
                name=b+'_'+alg
                for k,p in v.items(): out[name+'_'+k]=p
                res[name]=summary(out.y,v['p'],v['default'],v['recall90']);q=res[name]
                print(target,name,'AP',round(q['probability']['AP'],4),'Brier',round(q['probability']['Brier'],4),'recall',round(q['recall90']['failure_recall'],4),'FP',q['recall90']['FP'],flush=True)
        out.to_csv(dest/f'DG4_4_{target}_oof.csv',index=False)
        pairs=[('M6_SEL','M2_SEL'),('M6_SEL','B3'),('M6_SEL','B5'),('M6K_SEL','M6_SEL'),('M7_SEL','M6K_SEL'),('M4_SEL','M2_SEL'),('M5_SEL','M2_SEL')]
        report['targets'][target]={'n':len(out),'failures':int(out.y.sum()),'pooled':res,'fold_details':details,'comparisons':compare(out,pairs)}
        save_json(dest/'DG4_4_partial_report.json',report)
    report.update({'status':'PASS','new_elk_executions':0,'holdout_used':False,'output_sha256':{f'DG4_4_{t}_oof.csv':sha((dest/f'DG4_4_{t}_oof.csv').read_bytes()) for t in ['scientific','operational']}})
    save_json(dest/'DG4_4_report.json',report); print('DG4_4_STATUS = PASS',flush=True)
if __name__=='__main__':main()
