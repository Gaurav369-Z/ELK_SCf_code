#!/usr/bin/env python3
import argparse,json,platform
from pathlib import Path
import numpy as np,pandas as pd,sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import log_loss,average_precision_score
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
from threadpoolctl import threadpool_limits
from dg4_3_baselines import load,sha,save_json,prob_metrics,hard_metrics,threshold,predict
from dg4_4_models import make_model,GRID
SEED=20261207

def inner(d,seed):
    for i in range(100):
        s=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed+i).split(d,d.y,d.chemical_system))
        if all(d.iloc[a].y.nunique()==2 for a,b in s):
            return [(sorted(d.iloc[a].chemical_system.unique()),sorted(d.iloc[b].chemical_system.unique())) for a,b in s]
    raise ValueError('invalid inner split')

def fit(tr,te,folds,name,sets,N):
    assert not set(tr.chemical_system)&set(te.chemical_system)
    tr=tr.reset_index(drop=True); y=tr.y.to_numpy(); fs=sets.get(name,N)
    def pred(a,b,h):
        if name=='B3':
            table=a.groupby(N).y.agg(['sum','count']); lookup={(k):(v['sum']+1)/(v['count']+2) for k,v in table.iterrows()}; default=(a.y.sum()+1)/(len(a)+2)
            return np.array([lookup.get(tuple(v),default) for v in b[N].to_numpy()]),None
        obj=make_model('LR',h,fs,N).fit(a[fs].to_numpy(),a.y)
        return obj.predict_proba(b[fs].to_numpy())[:,1],obj
    candidates=[]
    for h in ([None] if name=='B3' else GRID['LR']):
        p=np.full(len(tr),np.nan)
        for tg,vg in folds:
            a=tr.chemical_system.isin(tg); b=tr.chemical_system.isin(vg)
            assert not (a&b).any() and (a|b).all() and np.isnan(p[b]).all()
            if b.any():p[b]=pred(tr[a],tr[b],h)[0]
        assert np.isfinite(p).all()
        candidates.append((log_loss(y,p,labels=[0,1]),h,p))
    loss,h,p=min(candidates,key=lambda x:x[0]); t=threshold(y,p); p,obj=pred(tr,te,h)
    return p,(p>=t).astype(int),obj,{'C':h,'threshold':t,'inner_log_loss':float(loss)}

def met(d,p,h):return {**prob_metrics(d.y,p),**hard_metrics(d.y,h)}
def evaluate(d,folds,names,sets,N):
    out=d[['point_id','chemical_system','material_id','prototype_family','y']].copy(); out['fold']=-1
    for name in names:out[name+'_p']=np.nan;out[name+'_h']=-1
    for f in folds:
        tr=d[d.chemical_system.isin(f['train_groups'])]; te=d.chemical_system.isin(f['test_groups']); out.loc[te,'fold']=f['fold']
        for n in names:
            p,h,_,_=fit(tr,d[te],f['inner'],n,sets,N);out.loc[te,n+'_p']=p;out.loc[te,n+'_h']=h
    assert not out.isna().any().any() and (out.fold>0).all()
    return out,{n:met(out,out[n+'_p'],out[n+'_h']) for n in names}

def calibration(y,p):
    z=logit(np.clip(p,1e-6,1-1e-6)); lr=LogisticRegression(C=1e6,max_iter=5000).fit(z[:,None],y)
    frame=pd.DataFrame({'p':p,'y':y,'bin':pd.qcut(p,5,duplicates='drop')}); bs=frame.groupby('bin',observed=True).agg(n=('y','size'),pred=('p','mean'),obs=('y','mean'))
    return {'mean_predicted':float(np.mean(p)),'observed':float(np.mean(y)),'intercept':float(lr.intercept_[0]),'slope':float(lr.coef_[0,0]),'bins':bs.to_dict('records'),'ECE':float(np.sum(bs.n*abs(bs.pred-bs.obs))/len(y))}

def main():
    cli=argparse.ArgumentParser();cli.add_argument('source',type=Path);cli.add_argument('baseline',type=Path);cli.add_argument('previous',type=Path);cli.add_argument('--output-dir',type=Path,required=True);cli.add_argument('--target',choices=['scientific','operational'],required=True);cli.add_argument('--skip-learning',action='store_true');cli.add_argument('--reuse-learning',action='store_true');args=cli.parse_args(); dest=args.output_dir;dest.mkdir(parents=True,exist_ok=True)
    a,l,m=load(args.source); b=json.loads((args.baseline/'DG4_3_baseline_report.json').read_text());r=json.loads((args.previous/'DG4_4_report.json').read_text());assert b['source_hashes']==r['source_hashes']==m['output_sha256'];assert r['baseline_hashes']==b['output_sha256']
    for root,report in [(args.baseline,b),(args.previous,r)]:
        for name,digest in report['output_sha256'].items():assert sha((root/name).read_bytes())==digest
    folds=json.loads((args.baseline/'DG4_3_group_splits.json').read_text())['folds'];sets=r['feature_sets'];N=m['feature_blocks']['N']; C=m['feature_blocks']['C'];S=m['feature_blocks']['S']
    target=args.target; d=(l if target=='scientific' else a).copy().reset_index(drop=True);d['y']=(d.target_scf_failure if target=='scientific' else 1-d.target_operational_success).astype(int)
    names=['B3','M5','M6']+(['M7'] if target=='operational' else [])
    old=pd.read_csv(args.previous/f'DG4_4_{target}_oof.csv').set_index('point_id').loc[d.point_id].reset_index();assert np.array_equal(old.y,d.y) and np.array_equal(old.chemical_system,d.chemical_system)
    oldnames={n:n if n=='B3' else n+'_LR' for n in names}; q={'stage':'DG4_5','target':target,'source_hashes':m['output_sha256'],'previous_hashes':r['output_sha256'],'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__},'new_elk_executions':0,'holdout_used':False}
    q['calibration']={n:calibration(old.y.to_numpy(),old[oldnames[n]+'_p'].to_numpy()) for n in names}
    q['original_metrics']={n:met(old,old[oldnames[n]+'_p'],old[oldnames[n]+'_recall90']) for n in names}
    q['learning_curve']={}; curve_records=[]; q['subset_splits']=[]
    cached=dest/f'{target}_learning_predictions.csv'
    if args.reuse_learning and cached.exists():
        cache=pd.read_csv(cached); assert len(cache)==len(d)*9*len(names) and not cache.duplicated(['train_groups','repeat','model','point_id']).any(); labels=d.set_index('point_id').y
    for size in ([] if args.skip_learning else [12,24,36]):
        metrics=[]
        for repeat in range(3):
            fs=[]
            for f in folds:
                rng=np.random.default_rng(SEED+100*repeat+f['fold']); tg=sorted(rng.permutation(f['train_groups'])[:size]); tr=d[d.chemical_system.isin(tg)]
                fs.append({'fold':f['fold'],'train_groups':tg,'test_groups':f['test_groups'],'inner':inner(tr,SEED+1000*size+100*repeat+f['fold'])})
            q['subset_splits'].append({'size':size,'repeat':repeat,'folds':fs})
            if args.reuse_learning and cached.exists():
                stats={}
                for n in names:
                    z=cache[(cache.train_groups==size)&(cache.repeat==repeat)&(cache.model==n)].copy(); assert set(z.point_id)==set(d.point_id);z['y']=z.point_id.map(labels);stats[n]=met(z,z.p,z.h)
            else:
                out,stats=evaluate(d,fs,names,sets,N)
                for n in names:
                    for pid,p,h in zip(out.point_id,out[n+'_p'],out[n+'_h']):curve_records.append((size,repeat,n,pid,p,h))
            metrics.append(stats)
        q['learning_curve'][str(size)]={n:{k:{'mean':float(np.mean([x[n][k] for x in metrics])),'min':float(min(x[n][k] for x in metrics)),'max':float(max(x[n][k] for x in metrics))} for k in ['AP','Brier','failure_recall','FP','log_loss']} for n in names}
        print(target,'learning groups',size, {n:round(q['learning_curve'][str(size)][n]['AP']['mean'],4) for n in names},flush=True)
    q['learning_curve_completed']=not args.skip_learning
    q['full_training_groups']=[len(f['train_groups']) for f in folds]
    if not args.skip_learning and not (args.reuse_learning and cached.exists()):pd.DataFrame(curve_records,columns=['train_groups','repeat','model','point_id','p','h']).to_csv(cached,index=False)
    save_json(dest/f'DG4_5_{target}_partial.json',q)
    lp=[]; detail=[]
    for i,fam in enumerate(sorted(d.prototype_family.unique())):
        te=d[d.prototype_family==fam]; groups=set(te.chemical_system);tr=d[~d.chemical_system.isin(groups)]; inn=inner(tr,SEED+500+i)
        z=te[['point_id','chemical_system','material_id','prototype_family','y']].copy(); dr={'family':fam,'n':len(te),'failures':int(te.y.sum()),'train_groups':tr.chemical_system.nunique(),'purged_other_family_rows':int(len(d)-len(te)-len(tr)),'inner':inn,'models':{}}
        for n in names:
            p,h,_,f=fit(tr,te,inn,n,sets,N);z[n+'_p']=p;z[n+'_h']=h;dr['models'][n]={**met(te,p,h),**f} if te.y.nunique()==2 else {'single_class':True,**f}
        lp.append(z);detail.append(dr)
    lp=pd.concat(lp);assert lp.point_id.is_unique and len(lp)==len(d);lp.to_csv(dest/f'{target}_prototype_oof.csv',index=False)
    q['prototype']={'pooled':{n:met(lp,lp[n+'_p'],lp[n+'_h']) for n in names},'families':detail}
    save_json(dest/f'DG4_5_{target}_partial.json',q)
    print(target,'prototype',{n:round(v['AP'],4) for n,v in q['prototype']['pooled'].items()},flush=True)
    ds=[]
    for g in sorted(old.chemical_system.unique()):
        x=old[old.chemical_system!=g];ds.append({'group':g,'AP_difference':float(average_precision_score(x.y,x.M6_LR_p)-average_precision_score(x.y,x.B3_p))})
    q['group_influence']={'min':min(ds,key=lambda x:x['AP_difference']),'max':max(ds,key=lambda x:x['AP_difference']),'all':ds}
    if target=='scientific':
        fs=sets['M6']; perm={k:np.full((100,len(d)),np.nan) for k in ['chemistry','structure','joint']}; coeff=[]
        for f in folds:
            tr=d[d.chemical_system.isin(f['train_groups'])];mask=d.chemical_system.isin(f['test_groups']);te=d[mask];h=r['targets'][target]['fold_details']['M6'][f['fold']-1]['algorithms']['LR']['params'];obj=make_model('LR',h,fs,N).fit(tr[fs].to_numpy(),tr.y);p=obj.predict_proba(te[fs].to_numpy())[:,1];assert np.allclose(p,old.loc[mask,'M6_LR_p'],atol=1e-7)
            num_names=obj.steps[0][1].named_transformers_['num'].steps[1][1].get_feature_names_out(N).tolist(); coeff.append(dict(zip(num_names+C+S,obj.steps[-1][1].coef_[0].tolist())))
            mats=te.drop_duplicates('material_id').set_index('material_id');ids=mats.index.to_numpy();rng=np.random.default_rng(SEED+f['fold'])
            for j in range(100):
                mapping=dict(zip(ids,rng.permutation(ids))); donor=te.material_id.map(mapping)
                for key,columns in [('chemistry',C),('structure',S),('joint',C+S)]:
                    x=te[fs].copy();x[columns]=mats.loc[donor,columns].to_numpy();perm[key][j,mask]=obj.predict_proba(x.to_numpy())[:,1]
        base=average_precision_score(old.y,old.M6_LR_p);q['permutation']={k:{'mean_AP_drop':float(np.mean([base-average_precision_score(d.y,p) for p in v])),'min':float(np.min([base-average_precision_score(d.y,p) for p in v])),'max':float(np.max([base-average_precision_score(d.y,p) for p in v]))} for k,v in perm.items()};q['coefficients']={k:{'median':float(np.median([v[k] for v in coeff])),'min':float(min(v[k] for v in coeff)),'max':float(max(v[k] for v in coeff))} for k in coeff[0]}
        print('permutation',q['permutation'],flush=True)
        scenarios={'clean_resolved':l[(l.target_scf_success==0)|(l.is_clean_success==1)].assign(y=lambda x:x.target_scf_failure.astype(int)), 'unknown_as_success':a.assign(y=lambda x:x.target_scf_failure.fillna(0).astype(int)), 'unknown_as_failure':a.assign(y=lambda x:x.target_scf_failure.fillna(1).astype(int))}
        q['robustness']={}
        for n,z in scenarios.items():
            out,stats=evaluate(z.reset_index(drop=True),folds,['B3','M6'],sets,N);q['robustness'][n]={'n':len(z),'failures':int(z.y.sum()),'metrics':stats};out.to_csv(dest/f'{n}_oof.csv',index=False);print('robustness',n,len(z),{k:round(v['AP'],4) for k,v in stats.items()},flush=True)
    q['status']='PASS';q['output_sha256']={p.name:sha(p.read_bytes()) for p in dest.glob('*.csv') if p.name.startswith(target) or (target=='scientific' and p.name.startswith(('clean','unknown')))};save_json(dest/f'DG4_5_{target}_report.json',q);print('DG4_5',target,'PASS',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
