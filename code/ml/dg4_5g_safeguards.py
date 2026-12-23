#!/usr/bin/env python3
import argparse,json,platform
from pathlib import Path
import numpy as np,pandas as pd,sklearn
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss,average_precision_score
from threadpoolctl import threadpool_limits
from dg4_3_baselines import load,sha,save_json,prob_metrics,hard_metrics,threshold,C_GRID,N
MODES=['clip','guard','hybrid']
def grid(tr,te,fs):
    tab=tr.groupby(N).y.agg(['sum','count']); lookup={k:(r['sum']+1)/(r['count']+2) for k,r in tab.iterrows()}; bp=np.array([lookup[tuple(r)] for r in te[N].to_numpy()])
    ns=StandardScaler().fit(tr[N]);poly=PolynomialFeatures(2,include_bias=False).fit(ns.transform(tr[N]));n2=StandardScaler().fit(poly.transform(ns.transform(tr[N])));xn=n2.transform(poly.transform(ns.transform(tr[N])));zn=n2.transform(poly.transform(ns.transform(te[N])))
    x=tr[fs].to_numpy();z=te[fs].to_numpy();mean=x.mean(0);std=x.std(0);floor=.001*np.maximum(1,np.abs(mean));near=std<=floor;scale=np.where(std==0,1,std)
    novel=~te.prototype_family.isin(set(tr.prototype_family)).to_numpy();far=(np.abs(z-mean)>5*np.maximum(std,floor)).any(1);mask=novel|far
    x=np.clip((x-mean)/scale,-5,5);z=np.clip((z-mean)/scale,-5,5);result={}
    for mode in ['clip','guard']:
        if mode=='guard':x[:,near]=0;z[:,near]=0
        xx=np.column_stack([xn,x]);zz=np.column_stack([zn,z])
        for c in C_GRID:
            p=LogisticRegression(C=c,max_iter=5000,solver='lbfgs').fit(xx,tr.y).predict_proba(zz)[:,1];result[mode,c]=p
            if mode=='guard':result['hybrid',c]=np.where(mask,bp,p)
    return bp,result,mask,novel,far,[f for f,b in zip(fs,near) if b]
def evaluate(d,splits,fs):
    out=d[['point_id','material_id','chemical_system','prototype_family','y']].copy();out['fold']='';details=[]
    for n in ['B3']+MODES:out[n+'_p']=np.nan;out[n+'_h']=-1
    for n in ['fallback','novel','far']:out[n]=False
    for f in splits:
        tr=d[d.chemical_system.isin(f['train_groups'])].reset_index(drop=True);test=f['test_mask'];te=d.loc[test];assert not set(tr.chemical_system)&set(te.chemical_system) and (out.loc[test,'fold']=='').all()
        pp={(mode,c):np.full(len(tr),np.nan) for mode in MODES for c in C_GRID};p0=np.full(len(tr),np.nan)
        for tg,vg in f['inner']:
            a=tr.chemical_system.isin(tg);b=tr.chemical_system.isin(vg);assert (a|b).all() and not (a&b).any() and np.isnan(p0[b]).all()
            base,vals,*_=grid(tr[a],tr[b],fs);p0[b]=base
            for k in pp:pp[k][b]=vals[k]
        assert np.isfinite(p0).all() and all(np.isfinite(p).all() for p in pp.values())
        base,vals,mask,novel,far,dropped=grid(tr,te,fs);y=tr.y.to_numpy();out.loc[test,'fold']=str(f['fold']);t0=threshold(y,p0);out.loc[test,'B3_p']=base;out.loc[test,'B3_h']=(base>=t0).astype(int);detail={'fold':str(f['fold']),'dropped':dropped,'fallback_materials':sorted(te.loc[mask,'material_id'].unique()),'models':{'B3':{'threshold':t0}}}
        for mode in MODES:
            c=min(C_GRID,key=lambda c:log_loss(y,pp[mode,c],labels=[0,1]));p=vals[mode,c];t=threshold(y,pp[mode,c]);out.loc[test,mode+'_p']=p;out.loc[test,mode+'_h']=(p>=t).astype(int);detail['models'][mode]={'C':c,'threshold':t,'inner_log_loss':float(log_loss(y,pp[mode,c],labels=[0,1]))}
        for n,v in [('fallback',mask),('novel',novel),('far',far)]:out.loc[test,n]=v
        details.append(detail)
    assert (out.fold!='').all() and np.isfinite(out[[n+'_p' for n in ['B3']+MODES]]).all().all()
    def met(z,n):return {**prob_metrics(z.y,z[n+'_p']),**hard_metrics(z.y,z[n+'_h'])}
    return out,{'pooled':{n:met(out,n) for n in ['B3']+MODES},'fallback_points':int(out.fallback.sum()),'fallback_materials':int(out.loc[out.fallback,'material_id'].nunique()),'novel_points':int(out.novel.sum()),'far_points':int(out.far.sum()),'fold_details':details,'per_fold':{f:{n:met(z,n) for n in ['B3']+MODES} for f,z in out.groupby('fold') if z.y.nunique()==2}}
def bootstrap(out,a,b,reps=2000):
    y=out.y.to_numpy();_,idx=np.unique(out.chemical_system,return_inverse=True);g=idx.max()+1;pa=out[a+'_p'].to_numpy();pb=out[b+'_p'].to_numpy();ha=out[a+'_h'].to_numpy();hb=out[b+'_h'].to_numpy()
    def calc(w):
        m=w>0;p=y==1;n=~p
        return [average_precision_score(y[m],pa[m],sample_weight=w[m])-average_precision_score(y[m],pb[m],sample_weight=w[m]),np.average((ha-hb)[p],weights=w[p]),np.average((ha-hb)[n],weights=w[n]),np.average((y-pa)**2-(y-pb)**2,weights=w)]
    v=[]
    for count in np.random.default_rng(20261207).multinomial(g,np.full(g,1/g),size=reps):
        w=count[idx]
        if w[y==1].sum() and w[y==0].sum():v.append(calc(w))
    return {k:{'difference':float(x),'interval':np.quantile(np.array(v)[:,i],[.025,.975]).tolist()} for i,(k,x) in enumerate(zip(['AP','recall','FPR','Brier'],calc(np.ones(len(y)))))}
def main():
    cli=argparse.ArgumentParser();cli.add_argument('source',type=Path);cli.add_argument('baseline',type=Path);cli.add_argument('ml',type=Path);cli.add_argument('validation',type=Path);cli.add_argument('--output-dir',type=Path,required=True);args=cli.parse_args();o=args.output_dir;o.mkdir(parents=True,exist_ok=True)
    a,l,m=load(args.source);br=json.loads((args.baseline/'DG4_3_baseline_report.json').read_text());mr=json.loads((args.ml/'DG4_4_report.json').read_text());assert br['source_hashes']==mr['source_hashes']==m['output_sha256']
    for root,r in [(args.baseline,br),(args.ml,mr)]:
        for name,h in r['output_sha256'].items():assert sha((root/name).read_bytes())==h,name
    folds=json.loads((args.baseline/'DG4_3_group_splits.json').read_text())['folds'];blocks=m['feature_blocks'];C,S=blocks['C'],blocks['S'];report={'stage':'DG4_5G','source_hashes':m['output_sha256'],'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__},'method':{'clip':'material z scores clipped at +/-5','guard':'clip and zero features with training std <=0.001*max(1,abs(mean))','hybrid':'guard + B3 if unseen prototype OR any material descriptor farther than 5*max(std,floor) from mean','selection':'same C grid, pooled inner log loss, mixed threshold selected inside training fold','bootstrap':'2000 fixed prediction chemical-system resamples'},'targets':{},'holdout_used':False,'new_elk_executions':0}
    if (o/'DG4_5G_partial.json').exists():
        previous=json.loads((o/'DG4_5G_partial.json').read_text());assert previous['source_hashes']==report['source_hashes'] and previous['method']==report['method'];report=previous
    for target,d,name,fs in [('scientific',l,'M6',C+S),('operational',a,'M5',S)]:
        d=d.copy().reset_index(drop=True);d['y']=(d.target_scf_failure if target=='scientific' else 1-d.target_operational_success).astype(int);v=json.loads((args.validation/f'DG4_5_{target}_report.json').read_text());assert v['source_hashes']==m['output_sha256'] and v['previous_hashes']==mr['output_sha256']
        for file,h in v['output_sha256'].items():assert sha((args.validation/file).read_bytes())==h,file
        old=pd.read_csv(args.ml/f'DG4_4_{target}_oof.csv').set_index('point_id').loc[d.point_id].reset_index();oldp=pd.read_csv(args.validation/f'{target}_prototype_oof.csv').set_index('point_id').loc[d.point_id].reset_index();assert np.array_equal(d.y,old.y) and np.array_equal(d.y,oldp.y)
        group=[{**f,'test_mask':d.chemical_system.isin(f['test_groups'])} for f in folds];proto=[]
        for f in v['prototype']['families']:
            test=d.prototype_family==f['family'];tg=sorted(set(d.chemical_system)-set(d.loc[test,'chemical_system']));proto.append({'fold':f['family'],'train_groups':tg,'test_mask':test,'inner':f['inner']})
        report['targets'].setdefault(target,{'model':name,'material_features':fs})
        for scheme,sp,orig in [('group',group,old),('prototype',proto,oldp)]:
            if scheme in report['targets'][target] and (o/f'{target}_{scheme}_oof.csv').exists():continue
            out,q=evaluate(d,sp,fs);col=name+'_LR' if scheme=='group' else name;hc='_recall90' if scheme=='group' else '_h';out['original_p']=orig[col+'_p'];out['original_h']=orig[col+hc];assert np.allclose(out.B3_p,orig.B3_p,atol=1e-12)
            q['original']={**prob_metrics(out.y,out.original_p),**hard_metrics(out.y,out.original_h)}
            if scheme=='group':q['paired_bootstrap']={x:bootstrap(out,*x.split('-')) for x in ['hybrid-B3','hybrid-original','guard-original']}
            out.to_csv(o/f'{target}_{scheme}_oof.csv',index=False);report['targets'][target][scheme]=q
            print(target,name,scheme,'fallback',q['fallback_materials'],{n:(round(x['AP'],4),round(x['failure_recall'],4),x['FP'],round(x['log_loss'],4)) for n,x in q['pooled'].items()},flush=True);save_json(o/'DG4_5G_partial.json',report)
    report['status']='PASS';report['output_sha256']={p.name:sha(p.read_bytes()) for p in o.glob('*.csv')};save_json(o/'DG4_5G_report.json',report);print('DG4_5G_STATUS = PASS',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
