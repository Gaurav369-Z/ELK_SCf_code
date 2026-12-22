#!/usr/bin/env python3
import argparse,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from dg4_3_baselines import load,save_json,sha
from dg4_4_models import make_model

def main():
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('previous',type=Path);p.add_argument('results',type=Path);args=p.parse_args()
    _,d,m=load(args.source); q=json.loads((args.results/'DG4_5_scientific_report.json').read_text());r=json.loads((args.previous/'DG4_4_report.json').read_text()); assert q['source_hashes']==r['source_hashes']==m['output_sha256'];d=d.copy();d['y']=d.target_scf_failure.astype(int)
    te=d[d.prototype_family=='CUBIC_PEROVSKITE_ABO3'];tr=d[~d.chemical_system.isin(te.chemical_system)];N=r['feature_sets']['M2'];fs=r['feature_sets']['M6'];h=next(x for x in q['prototype']['families'] if x['family']=='CUBIC_PEROVSKITE_ABO3')['models']['M6']['C']
    obj=make_model('LR',h,fs,N).fit(tr[fs].to_numpy(),tr.y);X=obj[:-1].transform(te[fs].to_numpy());coef=obj.steps[-1][1].coef_[0];names=obj.steps[0][1].named_transformers_['num'].steps[1][1].get_feature_names_out(N).tolist()+[x for x in fs if x not in N];sc=obj.steps[-2][1];proba=obj.predict_proba(te[fs].to_numpy())[:,1]
    data={'C':h,'n_test':len(te),'test_failures':int(te.y.sum()),'intercept':float(obj.steps[-1][1].intercept_[0]),'contributions':[{ 'feature':n,'mean_logit_contribution':float(v),'training_scale':float(s),'coefficient':float(c)} for n,v,s,c in zip(names,(X*coef).mean(axis=0),sc.scale_,coef)],'out_of_training_range':[{'feature':x,'training_min':float(tr[x].min()),'training_max':float(tr[x].max()),'test_min':float(te[x].min()),'test_max':float(te[x].max())} for x in fs if te[x].min()<tr[x].min()-1e-8 or te[x].max()>tr[x].max()+1e-8], 'failure_probabilities_on_actual_failures':{'min':float(proba[te.y==1].min()),'max':float(proba[te.y==1].max())},'new_elk_executions':0,'holdout_used':False}
    save_json(args.results/'DG4_5_perovskite_diagnostic.json',data)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
