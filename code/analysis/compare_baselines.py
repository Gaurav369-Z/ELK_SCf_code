#!/usr/bin/env python3
"""DG10.4E: retrospective B4/B5 comparator fits on ABC only; frozen B3/ML untouched.
Usage: python compare_baselines.py --root /path/to/analysis_inputs --output-dir /path/to/new/output
"""
import argparse, json, hashlib, tempfile, tarfile, zipfile, sys, platform, subprocess, os
from pathlib import Path
import numpy as np, pandas as pd, sklearn
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main(root,out):
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp); final=tmp/'final'; dev=tmp/'dev'; orig=tmp/'ablation'; repro=out/'reproduced_DG4_3'
        for folder in [final,dev,orig]: folder.mkdir()
        paths=[root/'DG5_Final_Validation_Data.tar.gz',root/'DG4_1_ML_development_dataset.tar.gz',root/'DG4_4_physics_informed_ML_package (1).zip']
        for p,d in zip(paths[:2],[final,dev]):
            with tarfile.open(p) as z: z.extractall(d,filter='data')
        with zipfile.ZipFile(paths[2]) as z: z.extractall(orig)
        f=final/'ml_development_v1/dg4_6'; freeze=json.loads((f/'DG4_6_freeze_manifest.json').read_text())
        checks={name:sha(f/name)==digest for digest,name in (line.split() for line in (f/'SHA256SUMS').read_text().splitlines() if line.strip())}; assert len(checks)==11 and all(checks.values())
        assert sha(f/'dg4_3_baselines.py')==sha(orig/'dg4_3_baselines.py')
        env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
        with (out/'reproduction.log').open('w') as log: subprocess.run([sys.executable,str(f/'dg4_3_baselines.py'),str(dev),'--output-dir',str(repro)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        reproduced={k:sha(repro/n)==freeze['source_reports'][k] for k,n in [('DG4_3','DG4_3_baseline_report.json'),('splits','DG4_3_group_splits.json')]}
        # Exact hashes are environment-sensitive; original procedure and metrics still reported if not exact.
        sys.path.insert(0,str(f)); import dg4_3_baselines as b
        from dg4_6_freeze import predict as frozen_predict
        a,l,manifest=b.load(dev); assert manifest['output_sha256']==freeze['source_hashes']
        folds=json.loads((repro/'DG4_3_group_splits.json').read_text())['folds']; rp=lambda p:pd.read_csv(p,float_precision='round_trip')
        features=rp(f/'DG4_6_Batch_D_features.csv'); frozen=rp(f/'DG4_6_Batch_D_frozen_predictions.csv'); assert features.point_id.equals(frozen.point_id) and len(features)==315
        assert not set(a.chemical_system)&set(features.chemical_system) and not set(a.structure_hash)&set(features.structure_hash)
        fm=json.loads((f/'DG4_6_frozen_models.json').read_text())['models']; predictions=frozen[['point_id','material_id','chemical_system','formula','prototype_family','structure_hash']+b.N].copy(); fit_records={}; development=[]
        for target,d in [('scientific',l),('operational',a)]:
            d=d.copy().reset_index(drop=True); d['y']=(d.target_scf_failure if target=='scientific' else 1-d.target_operational_success).astype(int)
            archived=rp(orig/f'DG4_4_{target}_oof.csv'); re=rp(repro/f'DG4_3_{target}_oof.csv'); assert archived.point_id.equals(re.point_id) and archived.y.equals(re.y) and archived.outer_fold.equals(re.outer_fold)
            for name in ['B3','B4','B5']:
                assert np.array_equal(re[name+'_recall90'],archived[name+'_recall90']) and np.allclose(re[name+'_p'],archived[name+'_p'],rtol=0,atol=2e-15)
            for name in ['B3','B4','B5','M2_LR','M2_RF','M2_HGB','M2_SEL', 'M6_LR' if target=='scientific' else 'M5_LR']:
                p=archived[name+'_p']; h=archived[name+'_recall90']; development.append({'endpoint':target,'model':name,**b.prob_metrics(archived.y,p),**b.hard_metrics(archived.y,h)})
            calc=frozen_predict(fm[target],features)
            for col in ['B3_p','route_p','risk_flag','B3_risk_flag']:
                assert np.allclose(calc[col],frozen[target+'_'+col],atol=1e-12,rtol=0)
            assert not calc.fallback.any()
            for name,pc,hc in [('B3','B3_p','B3_risk_flag'),('ML','route_p','risk_flag')]:
                predictions[f'{target}_{name}_p']=frozen[f'{target}_{pc}']; predictions[f'{target}_{name}_flag']=frozen[f'{target}_{hc}']
            # Equivalent full-ABC cross-fit selection procedure used to freeze the original model.
            fit_records[target]={}
            for name in ['B4','B5']:
                pp={c:np.full(len(d),np.nan) for c in b.C_GRID}
                for fold in folds:
                    tr=d.chemical_system.isin(fold['train_groups']); te=d.chemical_system.isin(fold['test_groups']); assert not (tr&te).any() and (tr|te).all()
                    for c in b.C_GRID: pp[c][te]=b.predict(name,d.loc[tr],d.loc[te],c)
                losses={c:float(log_loss(d.y,p,labels=[0,1])) for c,p in pp.items()}; c=min(b.C_GRID,key=lambda c:losses[c]); t=b.threshold(d.y.to_numpy(),pp[c]); assert np.isfinite(pp[c]).all()
                steps=[StandardScaler()];
                if name=='B5': steps += [PolynomialFeatures(2,include_bias=False),StandardScaler()]
                steps += [LogisticRegression(C=c,max_iter=5000,solver='lbfgs')]
                model=make_pipeline(*steps).fit(d[b.N].to_numpy(),d.y); p=model.predict_proba(features[b.N].to_numpy())[:,1]; assert np.array_equal(p,b.predict(name,d,features,c))
                predictions[f'{target}_{name}_p']=p; predictions[f'{target}_{name}_flag']=(p>=t).astype(int)
                fit_records[target][name]={'C':c,'threshold':t,'selection_logloss':losses,'selection_metrics':b.hard_metrics(d.y,pp[c]>=t),'features':b.N,'coefficients':model[-1].coef_[0].tolist(),'intercept':float(model[-1].intercept_[0]),'scalers':[{'mean':s.mean_.tolist(),'scale':s.scale_.tolist()} for s in model if isinstance(s,StandardScaler)],'polynomial_powers':model[1].powers_.tolist() if name=='B5' else None}
        # Persist predictions and model selection before loading outcomes for new evaluation.
        pd.DataFrame(development).to_csv(out/'development_metrics.csv',index=False)
        predictions.to_csv(out/'supplementary_predictions_before_join.csv',index=False,float_format='%.17g'); (out/'baseline_fit_parameters.json').write_text(json.dumps(fit_records,indent=2)+'\n')
        reg=pd.DataFrame(json.loads((final/'elk_dataset/dataset.json').read_text())); actual=pd.DataFrame(json.loads((final/'ml_development_v1/dg5_final_validation/DG5_3_Batch_D_actual_outcomes.json').read_text())); assert actual.point_id.is_unique and set(actual.point_id)==set(features.point_id)
        dr=reg[reg.point_id.isin(features.point_id)].set_index('point_id').sort_index(); ar=actual.set_index('point_id').sort_index(); pd.testing.assert_frame_equal(dr[ar.columns],ar,check_dtype=False)
        # All development scientific and operational labels match registry.
        av=a.merge(reg[['point_id','binary_target','structure_hash']],on='point_id',suffixes=('','_reg'),validate='one_to_one'); assert len(av)==945 and av.structure_hash.equals(av.structure_hash_reg) and np.allclose(av.target_scf_success,av.binary_target,equal_nan=True)
        d=predictions.merge(actual[['point_id','structure_hash','binary_target','scientific_label']],on=['point_id','structure_hash'],validate='one_to_one'); assert len(d)==315
        d.to_csv(out/'predictions_with_outcomes.csv',index=False,float_format='%.17g'); metrics=[]; contrasts=[]; within=[]; misses=[]
        for target in ['scientific','operational']:
            t=d[d.binary_target.notna()].copy() if target=='scientific' else d.copy(); y=(1-t.binary_target if target=='scientific' else 1-t.binary_target.eq(1)).astype(int).to_numpy(); assert (len(y),sum(y))==((303,54) if target=='scientific' else (315,66))
            models=['B3','B4','B5','ML']; ps={m:t[f'{target}_{m}_p'].to_numpy() for m in models}; hs={m:t[f'{target}_{m}_flag'].to_numpy() for m in models}
            def vals(m,w=None):
                good=np.ones(len(y),bool) if w is None else w>0; yy=y[good]; p=ps[m][good]; h=hs[m][good]; ww=None if w is None else w[good];
                if ww is None: ww=np.ones(len(yy))
                pos=ww[yy==1].sum(); neg=ww[yy==0].sum()
                return np.array([average_precision_score(yy,p,sample_weight=ww),roc_auc_score(yy,p,sample_weight=ww),ww[(yy==1)&(h==1)].sum()/pos,ww[(yy==0)&(h==1)].sum()/neg,np.average((yy-p)**2,weights=ww)])
            for m in models:
                metrics.append({'endpoint':target,'model':m,'n':len(y),'positive':int(sum(y)),**b.prob_metrics(y,ps[m]),**b.hard_metrics(y,hs[m]),'false_positive_rate':float(hs[m][y==0].mean())})
            # Within-setting AUC: only within identical numerical configurations, pooled positive-negative pairs.
            for m in models:
                wins=0.; pairs=0; informative=0
                for _,g in t.assign(y=y,p=ps[m]).groupby(b.N):
                    pp=g.loc[g.y==1,'p'].to_numpy(); nn=g.loc[g.y==0,'p'].to_numpy(); diff=pp[:,None]-nn[None,:]; pairs+=diff.size; informative+=bool(diff.size); ties=np.abs(diff)<=1e-14; wins+=np.sum((diff>0)&~ties)+.5*np.sum(ties)
                within.append({'endpoint':target,'model':m,'informative_configurations':informative,'positive_negative_pairs':pairs,'within_setting_auc':wins/pairs})
            for i in np.flatnonzero((y==1)&(hs['ML']==0)):
                misses.append({'endpoint':target,'point_id':t.iloc[i].point_id,'formula':t.iloc[i].formula,**{m+'_p':ps[m][i] for m in models},**{m+'_flag':int(hs[m][i]) for m in models}})
            groups,idx=np.unique(t.chemical_system,return_inverse=True); rng=np.random.default_rng(20261207)
            weights=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000)[:,idx]
            pos=weights@y; neg=weights@(1-y); good=(pos>0)&(neg>0); weights=weights[good]; pos=pos[good]; neg=neg[good]
            v={}; point={m:vals(m) for m in models}
            for m in models:
                # Exact tied-score weighted AP and ROC AUC, using score groups in descending order.
                scores,si=np.unique(ps[m],return_inverse=True); si=len(scores)-1-si
                mask=np.eye(len(scores))[si]; wp=weights@(mask*y[:,None]); wn=weights@(mask*(1-y)[:,None]); cp=wp.cumsum(1); cn=wn.cumsum(1)
                ap=(wp*np.divide(cp,cp+cn,out=np.zeros_like(cp),where=(cp+cn)>0)).sum(1)/pos
                auc=(wp*(neg[:,None]-cn+.5*wn)).sum(1)/(pos*neg)
                rec=(weights@(y*hs[m]))/pos; fpr=(weights@((1-y)*hs[m]))/neg; br=(weights@((y-ps[m])**2))/weights.sum(1)
                v[m]=np.column_stack([ap,auc,rec,fpr,br]); assert np.isfinite(v[m]).all()
                # Independently check the first 10 bootstrap draws against scikit-learn.
                for i in range(10): assert np.allclose(v[m][i],vals(m,weights[i]),atol=1e-12,rtol=0)
            for m in models[:-1]:
                diff=np.asarray(v['ML'])-np.asarray(v[m]);
                for i,metric in enumerate(['AP','ROC_AUC','recall','FPR','Brier']):
                    lo,hi=np.quantile(diff[:,i],[.025,.975]); contrasts.append({'endpoint':target,'comparison':'ML-'+m,'metric':metric,'difference':point['ML'][i]-point[m][i],'lower95':lo,'upper95':hi,'replicates':len(diff)})
        for name,rows in [('batch_D_metrics',metrics),('paired_bootstrap',contrasts),('within_setting_discrimination',within),('missed_failures',misses)]: pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
        report={'stage':'DG10.4E','status':'retrospective supplementary comparison','frozen_checks':checks,'reproduced_original_hashes':reproduced,'source_archive_sha256':{p.name:sha(p) for p in paths},'original_frozen_prediction_sha256':sha(f/'DG4_6_Batch_D_frozen_predictions.csv'),'original_frozen_model_sha256':sha(f/'DG4_6_frozen_models.json'),'training':'B4 and B5 fitted to development only, using original outer groups for full-ABC cross-fit C/threshold selection; Batch D already observed historically','bootstrap':'10000 fixed-prediction chemical-system clusters, seed 20261207; pointwise intervals','versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__},'within_setting_tie_tolerance':1e-14,'new_elk_runs':0,'original_predictor_refit':False}
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n'); print(pd.DataFrame(metrics).to_string(index=False)); print(pd.DataFrame(contrasts).to_string(index=False)); print(pd.DataFrame(within).to_string(index=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path('/path/to/analysis_inputs'));ap.add_argument('--output-dir',type=Path,required=True);args=ap.parse_args()
    with threadpool_limits(limits=1):main(args.root,args.output_dir)
