#!/usr/bin/env python3
"""DG6 retrospective cost analysis. No ELK execution or model fit.
Usage: python DG6_cost_replay.py DG5_Final_Validation_Data.tar.gz DG6_execution_metadata.json.gz
Requires numpy and pandas. Outputs a JSON report and two CSV tables in the current directory.
"""
import sys, json, gzip, tarfile, hashlib, io
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

archive, metadata = map(Path, sys.argv[1:3])
f = 'ml_development_v1/dg4_6/'
with tarfile.open(archive, 'r:gz') as tar:
    def read(path):
        return tar.extractfile(path).read()
    manifest = json.loads(read(f+'DG4_6_freeze_manifest.json'))
    for line in read(f+'SHA256SUMS').decode().splitlines():
        sha, name = line.split(maxsplit=1)
        assert hashlib.sha256(read(f+name.lstrip('*'))).hexdigest()==sha, name
    registry_bytes = read('elk_dataset/dataset.json')
    registry = json.loads(registry_bytes)
    audit = json.loads(read('ml_development_v1/dg5_final_validation/DG5_3_final_audit.json'))
    assert hashlib.sha256(registry_bytes).hexdigest()==audit['registry_sha256']
    pred = pd.read_csv(io.BytesIO(read(f+'DG4_6_Batch_D_frozen_predictions.csv')))
    old = json.loads(read('elk_dataset/interrupted_attempts/Batch_D_20261208T104528Z/dataset.json'))
    assert len(registry)==1321
    reg = {v['point_id']:v for v in registry}
    assert len(reg)==1321 and all(reg[v['point_id']]==v for v in old)
    previous = [v for v in registry if v['material_id'] not in set(pred.material_id)]
    assert len(previous)==1006
    assert hashlib.sha256((json.dumps(previous,indent=2,sort_keys=True)+'\n').encode()).hexdigest()==manifest['registry_sha256']
    batch = {m['material_id']:m['batch'] for m in audit['material_results']}
    assert Counter(batch.values())==dict.fromkeys('ABCD',21)
d = json.load(gzip.open(metadata,'rt'))
assert d['new_elk_executions']==0
rows=[]
for x in d['production_points']:
    p=x['point_id']; rr=reg[p]; mr=x['metadata_record']; m=mr['metadata']; e=m['execution']; pp=m['production_parameter_point']
    assert mr['read_status']=='OK' and mr['path']==rr['run_dir']+'/metadata.json'
    assert x['binary_target']==rr['binary_target'] and x['execution_class']==rr['execution_class']
    assert pp['point_id']==p and x['material_id']==rr['material_id']
    assert m['primitive_standard']['structure_sha256']==rr['structure_hash']
    assert (pp['kdist_invA'],pp['rgkmax'],pp['eta_G'])==(rr['kdist_invA'],rr['rgkmax'],rr['eta_G'])
    sec=e['wall_time_seconds_measured_by_wrapper']; assert np.isfinite(sec) and sec>=0
    rows.append(dict(point_id=p,material_id=x['material_id'],batch=batch[x['material_id']],target=x['binary_target'],execution_class=x['execution_class'],seconds=sec,start=e['started_utc'],finish=e['finished_utc'],timeout=e['timed_out'],return_code=e['return_code'],threads=e['omp_num_threads'],host=e['hostname'],elk_sha256=m['elk']['binary_sha256'],kdist=rr['kdist_invA'],R=rr['rgkmax'],eta=rr['eta_G'],structure_hash=rr['structure_hash'],source_sha256=m['source']['sha256']))
a=pd.DataFrame(rows); assert len(a)==1260 and a.point_id.is_unique
assert set(a.point_id)=={v['point_id'] for v in registry if v['material_id'] in batch}
assert a.threads.nunique()==a.host.nunique()==a.elk_sha256.nunique()==1
assert str(a.threads.iloc[0])=='32'
start=pd.to_datetime(a.start,utc=True); finish=pd.to_datetime(a.finish,utc=True)
assert np.allclose((finish-start).dt.total_seconds(),a.seconds,rtol=0,atol=.001)
order=np.argsort(start); assert (start.iloc[order[1:]].to_numpy()>=finish.iloc[order[:-1]].to_numpy()).all()
a['success']=a.target==1
h=a[a.batch=='D'].merge(pred,on='point_id',validate='one_to_one',suffixes=('','_pred'))
assert len(h)==315 and h.chemical_system.nunique()==21
for c in ['material_id','structure_hash','source_sha256']:
    assert h[c].equals(h[c+'_pred'])
assert h.success.sum()==249
rmt=pd.DataFrame([dict(material_id=x['material_id'],seconds=x['metadata']['execution']['wall_time_seconds_measured_by_wrapper'],return_code=x['metadata']['execution']['return_code']) for x in d['rmt_probes']]);assert len(rmt)==84 and rmt.material_id.is_unique and set(rmt.material_id)==set(batch)
assert (rmt.return_code==0).all()
report={'source_sha256':{'final_archive':hashlib.sha256(archive.read_bytes()).hexdigest(),'metadata':hashlib.sha256(metadata.read_bytes()).hexdigest()},'integrity':'PASS','production_hours':float(a.seconds.sum()/3600),'batch_hours':(a.groupby('batch').seconds.sum()/3600).to_dict(),'outcome_summary':a.groupby('execution_class').seconds.agg(['count','sum','median']).to_dict('index'),'rmt_hours':float(rmt.seconds.sum()/3600),'rmt_D_hours':float(rmt[rmt.material_id.isin(h.material_id)].seconds.sum()/3600),'unmeasured_interruption':d['interrupted_attempts'],'screening':{},'rank_replay':{},'paired_eta_replay':{},'new_elk_executions':0,'model_retraining':False}
# All flags and probabilities frozen. Order: lower risk flag, lower risk probability, stable point-ID tie-break.
policies={'actual':(['start'],[True]),'eta_high_rule':(['eta','R','kdist','point_id'],[False,True,False,True])}
for endpoint in ['scientific','operational']:
    for model in ['B3','ML']:
        flag=endpoint+('_B3_risk_flag' if model=='B3' else '_risk_flag'); prob=endpoint+('_B3_p' if model=='B3' else '_route_p');name=endpoint+'_'+model
        policies[name]=([flag,prob,'point_id'],[True,True,True]); low=h[h[flag]==0]
        report['screening'][name]={'attempts':len(low),'successes':int(low.success.sum()),'non_successes':int((~low.success).sum()),'hours':float(low.seconds.sum()/3600),'deferred_successes':int(h.success.sum()-low.success.sum())}
# Cluster bootstrap for exploratory last-success latency; fixed order, resampled chemical systems.
groups=sorted(h.chemical_system.unique()); rng=np.random.default_rng(20261207); weights=rng.multinomial(len(groups),[1/len(groups)]*len(groups),size=10000); boot={}; schedule=[]
for name,(cols,asc) in policies.items():
    g=h.sort_values(cols,ascending=asc).copy(); g['cum_hours']=g.seconds.cumsum()/3600; g['cum_successes']=g.success.cumsum();g['policy']=name;g['rank']=np.arange(1,len(g)+1);schedule.append(g[['policy','rank','point_id','chemical_system','seconds','success','cum_hours','cum_successes']]);
    n=g.cum_successes.to_numpy(); t=g.cum_hours.to_numpy(); j=int(np.searchsorted(n,249)); report['rank_replay'][name]={'hours_to_success_counts':{str(q):float(t[np.searchsorted(n,q)]) for q in [125,180,200,225,249]},'attempts_to_all_successes':j+1,'hours_for_all_315':float(t[-1])}
    w=weights[:,[groups.index(v) for v in g.chemical_system]]; last=np.max(np.where((w>0)&g.success.to_numpy(),np.arange(len(g)),-1),axis=1);boot[name]=(w*g.seconds.to_numpy()*(np.arange(len(g))<=last[:,None])).sum(axis=1)/3600
for endpoint in ['scientific','operational']:
    b=endpoint+'_B3';m=endpoint+'_ML'; diff=boot[b]-boot[m];report['rank_replay'][m]['paired_gain_hours_percentile95']=np.percentile(diff,[2.5,97.5]).tolist()
# Alternative endpoint: one successful SCF at either of the two eta levels, same material/k/R. No accuracy equivalence assumed.
pairs=h[h.kdist.isin([.06,.24])&h.R.isin([6,10])];assert len(pairs)==168
for name in ['eta_high_rule','scientific_B3','scientific_ML','operational_B3','operational_ML']:
    cols,asc=policies[name];cols=['eta'] if name=='eta_high_rule' else cols[:2]+['eta'];asc=[False] if name=='eta_high_rule' else asc[:2]+[False]
    used=[];succeeded=0;high=0
    for _,g in pairs.groupby(['material_id','kdist','R']):
        assert len(g)==2;g=g.sort_values(cols,ascending=asc);first=g.iloc[0];high+=int(first.eta==1.4);used.append(first.seconds)
        if first.success:succeeded+=1
        else:used.append(g.iloc[1].seconds);succeeded+=int(g.iloc[1].success)
    report['paired_eta_replay'][name]={'groups':84,'successful_groups':succeeded,'attempts':len(used),'hours':sum(used)/3600,'high_eta_first':high}
report['limitations']=['Retrospective scheduling order was specified after outcome collection; no new prospective policy trial.','All 315 points ultimately run: identical recorded total cost. Last-success milestone is observable retrospectively, not a deployment stopping rule.','RMT probe time separately measured; feature extraction, prediction, preparation and scheduling overhead not fully measured; interrupted attempt has unreadable metadata.','Eta pair endpoint is SCF termination only, not equivalent energy accuracy.','Wall times assumed invariant to replay order.']
Path('DG6_cost_report.json').write_text(json.dumps(report,indent=2)+'\n');a.to_csv('DG6_execution_timing.csv',index=False);pd.concat(schedule).to_csv('DG6_schedule_replay.csv',index=False)
print(json.dumps({k:report[k] for k in ['integrity','production_hours','rmt_hours','screening','rank_replay','paired_eta_replay']},indent=2))
