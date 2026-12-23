#!/usr/bin/env python3
"""Read-only local history inventory. No automatic certification or launch."""
import argparse,csv,hashlib,json,os,re
from pathlib import Path
from collections import defaultdict

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
ID=re.compile(r'mc3d-\d+',re.I)
def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True,help='Full f0_v project root, including previous F0/F1/F2 runs');p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.project.resolve();work=root/'f1_v0_1';bundle=Path(__file__).resolve().parent;freeze=read(bundle/'DG4_6_freeze_manifest.json');
    for n,h in freeze['output_sha256'].items():assert sha(bundle/n)==h,n
    reg=work/'elk_dataset/dataset.json';assert sha(reg)==freeze['registry_sha256'],'Active registry changed since freeze; investigate before launching.'
    man=work/'production_collection_v2/selection_package';d=read(man/'DG2R_batch_D.json');assert sha(man/'DG2R_batch_D.json')==freeze['batch_manifest_sha256']['D'];assert len(d)==21
    rows=read(reg);ids={x['mc3d_id'] for x in d};hashes={x['structure_hash'] for x in d};chems={x['chemical_system'] for x in d};forms={x['standardized_formula'] for x in d}
    assert not ids & {r['material_id'] for r in rows};assert not hashes & {r['structure_hash'] for r in rows}
    # Screen aliases and all known structures from the same chemical system.
    desc=work/'production_collection_v2/material_descriptors.csv';assert desc.is_file(),desc
    with desc.open() as f: pool=list(csv.DictReader(f))
    assert len(pool)==581 and len({r['mc3d_id'] for r in pool})==581
    aliases={r['mc3d_id'] for r in pool if r['chemical_system'] in chems or r['structure_hash'] in hashes}|ids
    # Known near-equivalent pair from the earlier redundancy screen.
    if 'mc3d-10759' in ids: aliases.add('mc3d-17590')
    # Do not mistake selection manifests or CIF inputs for historical executions.
    candidates=[];unidentified=[];unreadable=[];metadata_count=0;info_count=0;seen_meta=set();other_ids=set();walk_errors=[]
    def examine(path,raw,kind):
        s=str(path)+'\n'+raw;found={x.lower() for x in ID.findall(s)};hits=sorted(found&aliases); hh=sorted(h for h in hashes if h in s); # formula hits require explicit token boundaries
        ff=sorted(f for f in forms if re.search(r'(?<![A-Za-z0-9])'+re.escape(f)+r'(?![A-Za-z0-9])',s))
        other_ids.update(found)
        if hits or hh or ff:candidates.append({'path':str(path),'kind':kind,'id_matches':hits,'hash_matches':hh,'formula_token_matches':ff})
        if not found and not hh and not ff:unidentified.append({'path':str(path),'kind':kind})
    for folder,dirs,files in os.walk(root,followlinks=False,onerror=lambda e:walk_errors.append(str(e))):
        dirs[:]=sorted(x for x in dirs if x not in {'.git','__pycache__','.venv','venv'})
        here=Path(folder)
        if 'metadata.json' in files:
            m=here/'metadata.json';metadata_count+=1
            try:
                text=m.read_text();json.loads(text);examine(m,text,'metadata');seen_meta.add(here)
            except Exception as e:unreadable.append({'path':str(m),'error':str(e)})
        if 'INFO.OUT' in files:
            info_count+=1
            if here not in seen_meta:examine(here/'INFO.OUT','','raw_output_without_readable_local_metadata')
    report={'status':'REVIEW_REQUIRED_NOT_CERTIFIED','project_root':str(root),'registry_sha256':sha(reg),'holdout_manifest_sha256':sha(man/'DG2R_batch_D.json'),'holdout_ids':sorted(ids),'screened_same_chemistry_or_alias_ids':sorted(aliases),'metadata_count':metadata_count,'info_out_count':info_count,'candidate_matches':candidates,'unidentified_records':unidentified,'unreadable_metadata':unreadable,'walk_errors':walk_errors,'all_discovered_mc3d_ids':sorted(other_ids),'limitations':['Candidate formula matches can be false positives; inspect source structure and execution evidence.','No-ID raw outputs and runs outside project root or without scanned filenames require historical review.','Exact hashes and known aliases do not prove absence of all crystallographically equivalent structures.','No results are imported; no holdout calculation is launched.']}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ['status','metadata_count','info_out_count']},indent=2));print('Candidate matches:',len(candidates),'Unidentified:',len(unidentified),'Unreadable:',len(unreadable),'Walk errors:',len(walk_errors));print('REPORT:',a.output);print('DG4_6_HISTORY_GATE = REVIEW_REQUIRED')
if __name__=='__main__':main()
