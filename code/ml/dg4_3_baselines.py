#!/usr/bin/env python3
"""DG4.3: fixed nested grouped numerical-only baselines, no DFT/holdout use.
Usage: python3 dg4_3_baselines.py SOURCE --output-dir ml_development_v1/dg4_3
SOURCE is the DG4.1 archive or its extracted directory.
"""
import argparse, hashlib, io, json, tarfile, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, brier_score_loss,
    log_loss, confusion_matrix, matthews_corrcoef)

SEED=20261207
C_GRID=[0.01,0.1,1.,10.,100.]
RECALL_GOAL=.90
N=['kdist_invA','rgkmax','eta_G']
PROB=['B0','B3','B4','B5']
MODELS=['B0','B1','B2','B3','B4','B5']

def sha(b): return hashlib.sha256(b).hexdigest()
def save_json(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def load(source):
    def read(name):
        if source.is_dir(): return (source/name).read_bytes()
        with tarfile.open(source,'r:gz') as t:
            with t.extractfile(name) as f: return f.read()
    m=json.loads(read('DG4_1_dataset_manifest.json'))
    assert m['status']=='PASS' and m['feature_blocks']['N']==N
    for name,digest in m['output_sha256'].items(): assert sha(read(name))==digest,name
    a=pd.read_csv(io.BytesIO(read('development_all_945.csv')))
    l=pd.read_csv(io.BytesIO(read('development_labeled_910.csv')))
    pd.testing.assert_frame_equal(a[a.target_scf_success.notna()].reset_index(drop=True),l,check_dtype=False)
    assert len(a)==945 and len(l)==910 and a.point_id.is_unique
    assert a.material_id.nunique()==63 and a.chemical_system.nunique()==60
    assert a.target_scf_success.value_counts().to_dict()=={1.:765,0.:145}
    assert np.isfinite(a[N].to_numpy()).all()
    assert (a.groupby('material_id').size()==15).all()
    assert (a.target_operational_success==a.target_scf_success.eq(1).astype(int)).all()
    return a,l,m

def split(d,seed):
    y=d.target_scf_failure.astype(int).to_numpy(); g=d.chemical_system.to_numpy()
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
    result=[]
    for tr,te in cv.split(d[N],y,g):
        assert not set(g[tr])&set(g[te])
        assert len(set(y[tr]))==len(set(y[te]))==2
        result.append((sorted(set(g[tr])),sorted(set(g[te]))))
    assert sorted(x for _,te in result for x in te)==sorted(set(g))
    return result

def predict(name,tr,te,C=None):
    y=tr.y.to_numpy(); x=tr[N].to_numpy(); z=te[N].to_numpy()
    if name=='B0': return np.full(len(te),y.mean())
    if name=='B1': return (z[:,1]==10).astype(int)
    if name=='B2': return ((z[:,1]==10)&(z[:,2]==1)).astype(int)
    if name=='B3':
        table=tr.groupby(N).y.agg(['sum','count'])
        # Beta(1,1) prior; if configuration absent, use smoothed training prevalence.
        return np.array([(table.loc[tuple(p),'sum']+1)/(table.loc[tuple(p),'count']+2)
            if tuple(p) in table.index else (y.sum()+1)/(len(y)+2) for p in z])
    steps=[StandardScaler()]
    if name=='B5': steps += [PolynomialFeatures(degree=2,include_bias=False),StandardScaler()]
    steps += [LogisticRegression(C=C,max_iter=5000,solver='lbfgs')]
    model=make_pipeline(*steps).fit(x,y)
    assert list(model.classes_)==[0,1]
    return model.predict_proba(z)[:,1]

def hard_metrics(y,h,w=None):
    tn,fp,fn,tp=confusion_matrix(y,h,labels=[0,1],sample_weight=w).ravel()
    rec=tp/(tp+fn); spec=tn/(tn+fp)
    return {'TP':int(tp),'FP':int(fp),'TN':int(tn),'FN':int(fn),
        'accuracy':float((tp+tn)/(tp+tn+fp+fn)), 'failure_recall':float(rec),
        'failure_precision':float(tp/(tp+fp)) if tp+fp else None,
        'specificity':float(spec),'balanced_accuracy':float((rec+spec)/2),
        'MCC':float(matthews_corrcoef(y,h,sample_weight=w))}

def prob_metrics(y,p):
    return {'AP':float(average_precision_score(y,p)), 'ROC_AUC':float(roc_auc_score(y,p)),
        'Brier':float(brier_score_loss(y,p)), 'log_loss':float(log_loss(y,p,labels=[0,1]))}

def threshold(y,p):
    # Highest precision among cutoffs achieving >=90% inner OOF recall;
    # ties: higher recall, then higher threshold. p>=t means predicted failure.
    candidates=[]
    for t in np.unique(p):
        h=p>=t; tp=np.sum(h&(y==1)); fp=np.sum(h&(y==0)); rec=tp/np.sum(y==1)
        if rec>=RECALL_GOAL: candidates.append((tp/(tp+fp),rec,float(t)))
    return max(candidates)[2]

def inner_predictions(name,tr,inner,C):
    p=np.full(len(tr),np.nan)
    for train_groups,test_groups in inner:
        a=tr.chemical_system.isin(train_groups).to_numpy(); b=tr.chemical_system.isin(test_groups).to_numpy()
        assert not (a&b).any() and (a|b).all() and np.isnan(p[b]).all()
        assert tr.loc[a,'y'].nunique()==2 and tr.loc[b,'y'].nunique()==2
        p[b]=predict(name,tr.loc[a],tr.loc[b],C)
    assert np.isfinite(p).all()
    return p

def evaluate(d,folds,target):
    d=d.copy().reset_index(drop=True)
    d['y']=(d.target_scf_failure if target=='scientific' else 1-d.target_operational_success).astype(int)
    out=d[['point_id','material_id','chemical_system','batch','y']].copy()
    out['outer_fold']=-1
    for name in MODELS:
        out[name+'_default']=-1
        if name in PROB:
            out[name+'_p']=np.nan; out[name+'_recall90']=-1
    details=[]
    for fold in folds:
        tr=d[d.chemical_system.isin(fold['train_groups'])].reset_index(drop=True)
        test=d.chemical_system.isin(fold['test_groups']).to_numpy(); te=d.loc[test]
        assert tr.y.nunique()==te.y.nunique()==2 and len(tr)+len(te)==len(d)
        assert (out.loc[test,'outer_fold']==-1).all()
        out.loc[test,'outer_fold']=fold['fold']
        detail={'fold':fold['fold'],'n_train':len(tr),'n_test':len(te),'test_failures':int(te.y.sum()),'models':{}}
        for name in MODELS:
            C=None
            if name in PROB:
                grid=C_GRID if name in ['B4','B5'] else [None]
                pp=[inner_predictions(name,tr,fold['inner'],c) for c in grid]
                losses=[log_loss(tr.y,p,labels=[0,1]) for p in pp]
                i=int(np.argmin(losses)); C=grid[i]; p_inner=pp[i]
                t=threshold(tr.y.to_numpy(),p_inner)
                p=predict(name,tr,te,C)
                out.loc[test,name+'_p']=p
                out.loc[test,name+'_recall90']=(p>=t).astype(int)
                out.loc[test,name+'_default']=(p>=.5).astype(int)
                detail['models'][name]={'C':C,'inner_log_losses':{str(c):float(v) for c,v in zip(grid,losses)},
                    'threshold':t,'inner_threshold_metrics':hard_metrics(tr.y,p_inner>=t),
                    'probability':prob_metrics(te.y,p),'default':hard_metrics(te.y,p>=.5),
                    'recall90':hard_metrics(te.y,p>=t)}
            else:
                h=predict(name,tr,te)
                out.loc[test,name+'_default']=h
                detail['models'][name]={'default':hard_metrics(te.y,h)}
        details.append(detail)
    assert (out.outer_fold>=1).all()
    assert not out.isna().any().any()
    assert all(set(out[c].unique())<={0,1} for c in out if c.endswith(('_default','_recall90')))
    results={}
    for name in MODELS:
        r={'default':hard_metrics(out.y,out[name+'_default'])}
        if name in PROB:
            p=out[name+'_p'].to_numpy(); y=out.y.to_numpy()
            r['probability']=prob_metrics(y,p)
            r['recall90']=hard_metrics(y,out[name+'_recall90'])
            # Equal-width reliability bins (descriptive pooled cross-fitted calibration).
            bins=np.minimum((p*10).astype(int),9)
            r['calibration']=[{'bin':int(b),'n':int((bins==b).sum()),'mean_p':float(p[bins==b].mean()),
                'observed_failure_rate':float(y[bins==b].mean())} for b in np.unique(bins)]
        results[name]=r
    return out,{'n':len(out),'failures':int(out.y.sum()),'pooled':results,'folds':details}

def bootstrap(out,replicates=4000):
    # Fixed OOF predictions; conditional uncertainty, no refitting in bootstrap.
    y=out.y.to_numpy(); groups,idx=np.unique(out.chemical_system,return_inverse=True)
    p={k:out[k+'_p'].to_numpy() for k in ['B3','B4','B5']}
    rng=np.random.default_rng(SEED+100)
    values={k:[] for k in ['B4-B3','B5-B3']}
    for w in rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=replicates):
        sw=w[idx]; good=sw>0
        if len(np.unique(y[good]))<2: continue
        ap={k:average_precision_score(y[good],v[good],sample_weight=sw[good]) for k,v in p.items()}
        for k in ['B4','B5']: values[k+'-B3'].append(ap[k]-ap['B3'])
    return {k:{'replicates':len(v),'AP_difference':float(average_precision_score(y,p[k[:2]])-average_precision_score(y,p['B3'])),
        '95_percentile_interval':np.quantile(v,[.025,.975]).tolist()} for k,v in values.items()}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('source',type=Path); parser.add_argument('--output-dir',type=Path,default=Path('dg4_3')); args=parser.parse_args()
    a,l,m=load(args.source); dest=args.output_dir; dest.mkdir(parents=True,exist_ok=True)
    folds=[]
    for i,(tr,te) in enumerate(split(l,SEED),1):
        inn=split(l[l.chemical_system.isin(tr)].reset_index(drop=True),SEED+i)
        folds.append({'fold':i,'train_groups':tr,'test_groups':te,'inner':inn})
    save_json(dest/'DG4_3_group_splits.json',{'group':'chemical_system','seed':SEED,'folds':folds})
    report={'stage':'DG4_3','source_hashes':m['output_sha256'],'source_registry_sha256':m['source_registry_sha256'],
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},
        'method':{'outer_folds':5,'inner_folds':5,'seed':SEED,'group':'chemical_system','features':N,'positive_class':'failure / operational non-success',
        'C_grid':C_GRID,'tuning_metric':'inner pooled OOF log loss','B3_prior':'Beta(1,1)','B5':'degree-2 polynomial main effects, squares, pairwise interactions',
        'recall_policy':'maximize inner pooled OOF precision subject to recall >=0.90; ties higher recall then higher threshold',
        'probability_metrics':'average precision (stepwise PR area), ROC AUC, Brier and log loss; hard rules not scored as probabilities',
        'bootstrap':'4000 group-resampled fixed OOF predictions, conditional percentile intervals, no refitting'},'targets':{}}
    for target,data in [('scientific',l),('operational',a)]:
        out,res=evaluate(data,folds,target)
        res['AP_differences_vs_B3']=bootstrap(out)
        out.to_csv(dest/f'DG4_3_{target}_oof.csv',index=False)
        report['targets'][target]=res
        print('\n'+target.upper(),len(out),int(out.y.sum()))
        for k,v in res['pooled'].items():
            print(k, 'AP',round(v['probability']['AP'],4) if 'probability' in v else '-', 'default',v['default'],'recall90',v.get('recall90'))
        print('AP differences:',res['AP_differences_vs_B3'])
    report['output_sha256']={name:sha((dest/name).read_bytes()) for name in ['DG4_3_group_splits.json','DG4_3_scientific_oof.csv','DG4_3_operational_oof.csv']}
    report.update({'status':'PASS','new_elk_executions':0,'holdout_used':False})
    save_json(dest/'DG4_3_baseline_report.json',report)
    print('\nDG4_3_STATUS = PASS')
if __name__=='__main__': main()
