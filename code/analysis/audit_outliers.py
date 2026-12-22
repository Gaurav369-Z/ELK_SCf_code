#!/usr/bin/env python3
"""Audit energy outliers in archived ELK results."""
import argparse, csv, hashlib, json, math, re, statistics, tarfile
from collections import Counter, defaultdict
from pathlib import Path

HA_EV = 27.211386245988
THRESHOLD_EV = 10.0  # retrospective audit trigger, not a convergence criterion
FILES = {'elk.in','INFO.OUT','TOTENERGY.OUT','DTOTENERGY.OUT','RMSDVS.OUT','metadata.json','stdout.log','stderr.log'}
NUM = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?'
COMPONENTS = ('electron kinetic','Coulomb','exchange','correlation','electron entropic')
DETAILS = ('Fermi','sum of occupied eigenvalues','core electron kinetic','Coulomb potential','nuclear-nuclear','electron-nuclear','Hartree','Madelung','xc potential')
def sha(b): return hashlib.sha256(b).hexdigest()
def read_csv(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def write_csv(p, rows):
    assert rows, p
    with p.open('w',newline='') as f:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def b(v): return v=='True'
def n(v): return float(v.replace('D','E').replace('d','e'))
def last(text,key):
    v=re.findall(r'^\s*'+re.escape(key)+r'\s*:\s*('+NUM+')',text,re.M)
    assert v, key
    return n(v[-1])
def values(text): return [n(v) for v in text.split()]
def strip_blocks(text,keys):
    lines=text.splitlines()
    return '\n'.join(l for i,l in enumerate(lines) if l.strip() not in keys and not(i and lines[i-1].strip() in keys))
def block(text,key):
    lines=text.splitlines()
    i=lines.index(key)
    return lines[i+1].strip()
def atomcount(text):
    lines=text.splitlines(); i=lines.index('atoms')+1
    ns=int(lines[i]); i+=1; atoms=0
    for _ in range(ns):
        i+=1; count=int(lines[i]); atoms+=count; i+=1+count
    return atoms
def quantile(vals,p):
    a=sorted(vals); h=(len(a)-1)*p; i=int(h); return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(h-i)
def key(s): return s.lower().replace(' ','_').replace('-','_')
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for f in ('raw-archive','registry-archive','canonical-csv','pairs-csv','input-manifest','outdir'):
        ap.add_argument('--'+f,type=Path,required=True)
    a=ap.parse_args(); out=a.outdir; out.mkdir(parents=True,exist_ok=True)
    canonical={x['point_id']:x for x in read_csv(a.canonical_csv)}
    manifests={x['point_id']:x for x in read_csv(a.input_manifest)}
    with tarfile.open(a.registry_archive,'r:*') as t:
        registry={x['point_id']:x for x in json.load(t.extractfile('elk_dataset/dataset.json'))}
    pairs=read_csv(a.pairs_csv)
    success=[x for x in pairs if b(x['both_success'])]
    extreme=sorted([x for x in success if float(x['abs_meV_atom'])>THRESHOLD_EV*1000],key=lambda x:-float(x['abs_meV_atom']))
    ids={x[k] for x in extreme for k in ('low_id','high_id')}
    assert len(canonical)==1260 and len(success)==1212 and len(extreme)==14 and len(ids)==22
    raw=defaultdict(dict)
    with tarfile.open(a.raw_archive,'r|gz') as t:
        for m in t:
            if m.isfile() and m.name.count('/')==1:
                point,f=m.name.split('/')
                if point in ids and f in FILES:
                    assert f not in raw[point]
                    raw[point][f]=t.extractfile(m).read()
    assert set(raw)==ids and all(set(x)==FILES for x in raw.values())
    endpoints={}; events=[]; metas={}; inputs={}; comps={}
    for pid in sorted(ids):
        c=canonical[pid]; r=registry[pid]; g=manifests[pid]; rb=raw[pid]
        ar={f:v.decode(errors='replace') for f,v in rb.items()}
        m=json.loads(ar['metadata.json']); metas[pid]=m
        el=m['elk']; ex=m['execution']; pr=m['parsed_result']; prod=m['production_parameter_point']
        info=ar['INFO.OUT']; inp=inputs[pid]=ar['elk.in']; natoms=int(c['natoms'])
        e=values(ar['TOTENERGY.OUT']); de=values(ar['DTOTENERGY.OUT']); dv=values(ar['RMSDVS.OUT'])
        ie=last(info,'total energy')
        assert all(math.isfinite(x) for x in (e[-1],de[-1],dv[-1],ie))
        assert r['scientific_label']==c['label']=='SCF_SUCCESS' and r['energy_valid'] and b(c['success'])
        assert len({r['natoms'],natoms,m['primitive_standard']['n_sites'],atomcount(inp),int(last(info,'Total number of atoms per unit cell'))})==1
        assert r['structure_hash']==c['structure_hash']==m['primitive_standard']['structure_sha256']
        assert r['parameter_execution_gate']=='PASS'
        assert ex['return_code']==pr['return_code']==prod['return_code']==0 and not ex['timed_out']
        assert 'Convergence targets achieved' in info and 'Self-consistent loop stopped' in info
        assert de[-1]<=1e-6 and dv[-1]<=1e-7
        assert abs(de[-1]-float(c['last_dE']))<1e-12 and abs(dv[-1]-float(c['last_dV']))<1e-12
        assert all(abs(e[-1]-j)<1e-8 for j in (ie,r['energy_hartree'],float(c['energy_Ha']),pr['total_energy_hartree_per_cell']))
        assert sha(rb['elk.in'])==g['archived_final_input_sha256']
        assert m['elk']['elk_in_sha256']==g['base_input_sha256_recorded']
        assert prod['point_id']==pid
        assert float(c['kdist'])==r['kdist_invA']==prod['kdist_invA']
        assert float(c['R'])==r['rgkmax']==prod['rgkmax']==float(block(inp,'rgkmax'))
        assert float(c['eta'])==r['eta_G']==prod['eta_G']
        assert abs(float(c['gmaxvr'])-float(block(inp,'gmaxvr')))<1e-8
        assert tuple(map(int,block(inp,'ngridk').split()))==tuple(r['ngridk'])
        assert b(c['clean'])==(r['raw_status']=='SUCCESS_CLEAN')==(m['status']=='SUCCESS_CLEAN')
        warnings={}
        for log in ('stdout.log','stderr.log','INFO.OUT'):
            text=ar[log]
            matches=list(re.finditer(r'(?i)\bwarning\s*\(([^)]+)\)\s*:',text))
            wc=Counter(j.group(1).lower() for j in matches); warnings[log]=wc
            groups=defaultdict(list)
            for i,j in enumerate(matches):
                end=matches[i+1].start() if i+1<len(matches) else len(text)
                msg=text[j.start():end].split('\n\n',1)[0].strip()
                groups[j.group(1).lower()].append(msg)
            for tag,ms in sorted(groups.items()):
                loops=[int(z) for msg in ms for z in re.findall(r's\.c\.\s*loop\s*(\d+)',msg,re.I)]
                events.append(dict(point_id=pid,source=log,warning_tag=tag,event_count=len(ms),first_reported_loop=min(loops) if loops else '',last_reported_loop=max(loops) if loops else '',first_excerpt=' '.join(ms[0].split())[:500],last_excerpt=' '.join(ms[-1].split())[:500]))
        tags=set().union(*(set(x) for x in warnings.values()))
        assert bool(tags)==(not b(c['clean']))
        comp={key(k):last(info,k) for k in COMPONENTS+DETAILS}
        residual=sum(comp[key(k)] for k in COMPONENTS)-ie
        assert abs(residual)<1e-5, (pid,residual)
        comps[pid]=comp
        ep=dict(point_id=pid,material_id=c['material_id'],formula=c['formula'],batch=c['batch'],natoms=natoms,kdist=c['kdist'],R=c['R'],eta=c['eta'],mesh=c['mesh'],raw_status=r['raw_status'],scientific_label=r['scientific_label'],n_energy_entries=len(e),n_dE_entries=len(de),n_dV_entries=len(dv),energy_TOTENERGY_Ha=e[-1],energy_INFO_Ha=ie,energy_registry_Ha=r['energy_hartree'],energy_metadata_Ha=pr['total_energy_hartree_per_cell'],energy_canonical_Ha=c['energy_Ha'],last_dE_Ha=de[-1],last_dV=dv[-1],return_code=0,timed_out=False,raw_convergence_marker=True,raw_loop_stop_marker=True,parameter_execution_gate=r['parameter_execution_gate'],structure_hash=c['structure_hash'],binary_sha256_recorded=el['binary_sha256'],species_sha256_recorded=json.dumps(el['species_file_sha256'],sort_keys=True),metadata_base_input_sha256=el['elk_in_sha256'],archived_final_input_sha256=sha(rb['elk.in']),final_input_hash_matches_manifest=True,metadata_base_matches_final=(el['elk_in_sha256']==sha(rb['elk.in'])),stdout_warning_events=sum(warnings['stdout.log'].values()),stderr_warning_events=sum(warnings['stderr.log'].values()),INFO_warning_events=sum(warnings['INFO.OUT'].values()),warning_tags=';'.join(sorted(tags)),final_calculated_charge=last(info,'total calculated charge'),final_required_charge=last(info,'total charge'),final_charge_error=last(info,'error'),component_sum_residual_Ha=residual,**{f'sha256_{f}':sha(rb[f]) for f in sorted(FILES)})
        endpoints[pid]=ep
    suspect={pid for pid,e in endpoints.items() if e['warning_tags']}
    assert len(suspect)==9
    pair_out=[]; component_out=[]
    for i,p in enumerate(extreme,1):
        lo,hi=p['low_id'],p['high_id']; l,h=endpoints[lo],endpoints[hi]; cl,ch=canonical[lo],canonical[hi]; factor=p['factor']
        assert l['material_id']==h['material_id']==p['material_id'] and l['natoms']==h['natoms'] and l['structure_hash']==h['structure_hash']
        assert [f for f in ('kdist','R','eta') if cl[f]!=ch[f]]==[factor]
        assert float(cl[factor])==float(p['low']) and float(ch[factor])==float(p['high'])
        keys={'kdist':{'ngridk'},'R':{'rgkmax','gmaxvr'},'eta':{'gmaxvr'}}[factor]
        assert strip_blocks(inputs[lo],keys)==strip_blocks(inputs[hi],keys)
        assert metas[lo]['elk']['binary_sha256']==metas[hi]['elk']['binary_sha256'] and metas[lo]['elk']['species_file_sha256']==metas[hi]['elk']['species_file_sha256'] and metas[lo]['protocol']==metas[hi]['protocol']
        delta=(h['energy_TOTENERGY_Ha']-l['energy_TOTENERGY_Ha'])*HA_EV/l['natoms']
        assert abs(delta*1000-float(p['signed_meV_atom']))<1e-5
        assert {lo,hi}&suspect
        ds={key(k)+'_delta_eV_atom':(comps[hi][key(k)]-comps[lo][key(k)])*HA_EV/l['natoms'] for k in COMPONENTS}
        resid=sum(ds.values())-delta
        assert abs(resid)<1e-4
        dominant=max(ds,key=lambda a:abs(ds[a]))
        pair_out.append(dict(audit_id=f'X{i:02}',**p,low_energy_Ha=l['energy_TOTENERGY_Ha'],high_energy_Ha=h['energy_TOTENERGY_Ha'],recomputed_signed_eV_atom=delta,recomputed_abs_eV_atom=abs(delta),low_warning_tags=l['warning_tags'],high_warning_tags=h['warning_tags'],warning_pattern=('both_warned' if lo in suspect and hi in suspect else 'low_warned' if lo in suspect else 'high_warned'),matched_structure_atom_count=True,matched_protocol_binary_species_records=True,matched_except_allowed_input_blocks=True,allowed_input_blocks=';'.join(sorted(keys)),largest_absolute_component=dominant,largest_component_delta_eV_atom=ds[dominant],interpretation='Verified archival discrepancy; warning-associated numerical-quality concern; physical state and unique cause unresolved'))
        component_out.append(dict(audit_id=f'X{i:02}',low_id=lo,high_id=hi,formula=p['formula'],**ds,total_delta_eV_atom=delta,component_sum_residual_eV_atom=resid))
    assert len({x['material_id'] for x in extreme})==8
    extreme_keys={(x['low_id'],x['high_id']) for x in extreme}
    affected={x['material_id'] for x in extreme}
    subsets={
        'all_operational_SCF_success_pairs':success,
        'exclude_only_14_extreme_pairs':[x for x in success if (x['low_id'],x['high_id']) not in extreme_keys],
        'exclude_all_pairs_touching_9_warned_extreme_endpoints':[x for x in success if not ({x['low_id'],x['high_id']}&suspect)],
        'both_endpoints_warning_free':[x for x in success if b(x['both_clean'])],
        'at_least_one_warning_endpoint':[x for x in success if not b(x['both_clean'])],
        'exclude_all_8_affected_materials':[x for x in success if x['material_id'] not in affected],
    }
    sensitivity=[]
    for name,ss in subsets.items():
        v=[float(x['abs_meV_atom']) for x in ss]
        sensitivity.append(dict(subset=name,pairs=len(v),materials=len({x['material_id'] for x in ss}),median_meV_atom=statistics.median(v),p90_meV_atom=quantile(v,.9),p95_meV_atom=quantile(v,.95),max_meV_atom=max(v),max_eV_atom=max(v)/1000,within_1meV=sum(x<=1 for x in v),within_5meV=sum(x<=5 for x in v),within_10meV=sum(x<=10 for x in v),over_10eV=sum(x>10000 for x in v)))
    lookup={(r['material_id'],float(r['kdist']),float(r['R']),float(r['eta'])):r for r in canonical.values()}
    material_batch={r['material_id']:r['batch'] for r in canonical.values()}
    # Existing matched interaction: eta change at R10 minus eta change at R6, averaged over material and k=.06,.24.
    interaction=[]
    for label,batches in [('all','ABCD'),('development','ABC'),('independent','D')]:
        for excluded in (False,True):
            mids=[mid for mid,bat in material_batch.items() if bat in batches and (not excluded or mid not in affected)]
            for endpoint in ('success','clean'):
                gains={6:[],10:[]}
                for mid in mids:
                    for k in (.06,.24):
                        for R in (6,10):
                            gains[R].append(int(b(lookup[mid,k,R,1.4][endpoint]))-int(b(lookup[mid,k,R,1.0][endpoint])))
                x,y=(100*statistics.mean(gains[r]) for r in (6,10))
                interaction.append(dict(cohort=label,subset='exclude_8_affected_materials' if excluded else 'all_materials',endpoint=endpoint,materials=len(mids),matched_k_material_units=len(gains[6]),gain_R6_pp=x,gain_R10_pp=y,interaction_pp=y-x))
    write_csv(out/'outlier_pair_audit.csv',pair_out)
    write_csv(out/'endpoint_audit.csv',list(endpoints.values()))
    write_csv(out/'warning_event_summary.csv',events)
    write_csv(out/'endpoint_energy_components.csv',[dict(point_id=p,**c) for p,c in comps.items()])
    write_csv(out/'pair_component_deltas.csv',component_out)
    write_csv(out/'energy_sensitivity.csv',sensitivity)
    write_csv(out/'cutoff_interaction_sensitivity.csv',interaction)
    inputs_manifest={name:sha(getattr(a,name).read_bytes()) for name in ('raw_archive','registry_archive','canonical_csv','pairs_csv','input_manifest')}
    result=dict(canonical_points=len(canonical),successful_pairs=len(success),extreme_pairs=len(extreme),affected_materials=len(affected),unique_endpoints=len(ids),warned_endpoints=len(suspect),clean_endpoints=len(ids-suspect),pair_warning_patterns=dict(Counter(x['warning_pattern'] for x in pair_out)),new_elk_executions=0,new_model_fits=0,source_sha256=inputs_manifest,energy_sensitivity=sensitivity,cutoff_interaction_sensitivity=interaction)
    (out/'audit_summary.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','energy_sensitivity','cutoff_interaction_sensitivity')},indent=2))
if __name__=='__main__': main()
