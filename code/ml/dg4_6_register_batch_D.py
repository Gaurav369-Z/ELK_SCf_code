#!/usr/bin/env python3
"""Read-only identity checks, then register Batch D only if all checks pass.
No ELK execution or model fitting. Run from f1_v0_1.
"""
import argparse, csv, hashlib, json, re, shlex
from pathlib import Path
from itertools import product
from collections import Counter

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    return json.loads(p.read_text())

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def input_species(path):
    lines = [line.split("!",1)[0].strip()
             for line in path.read_text().splitlines()]
    lines = [s for s in lines if s and not s.startswith("#")]
    i = next(i for i,s in enumerate(lines) if s.lower()=="atoms")
    n = int(lines[i+1].split()[0])
    require(n>0, "Invalid atoms block")
    i += 2
    elements = set()
    for _ in range(n):
        file = Path(shlex.split(lines[i])[0]).name
        symbol = re.fullmatch(r"([A-Z][a-z]?)\.in",file)
        require(symbol is not None, f"Unknown species filename: {file}")
        elements.add(symbol.group(1))
        nat = int(lines[i+1].split()[0])
        require(nat>0, "Invalid species atom count")
        i += 2 + nat
    return elements

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm-no-external-history", action="store_true")
    args=parser.parse_args()
    require(args.confirm_no_external_history,
            "Confirm no known unrecorded/external holdout results first.")
    root=Path.cwd().resolve()
    package=root/"production_collection_v2/selection_package"
    freeze_dir=root/"ml_development_v1/dg4_6"
    review_path=Path(__file__).resolve().parent/"DG4_6_history_path_review.json"
    inv_path=Path.home()/"Desktop/DG4_6_history_inventory.json"
    require(sha(review_path)=="e0ab9bcb03c1fb8438db823acc6d48a243ecdaf952f4ba856b6d286461a130d7","Review file changed")
    review=load(review_path)
    require(sha(inv_path)==review["inventory_sha256"],"Inventory changed")
    freeze=load(freeze_dir/"DG4_6_freeze_manifest.json")
    registry_path=root/"elk_dataset/dataset.json"
    manifest_path=package/"DG2R_batch_D.json"
    require(sha(registry_path)==review["registry_sha256"]==freeze["registry_sha256"],
            "Registry changed since freeze")
    require(sha(manifest_path)==review["holdout_manifest_sha256"]==freeze["batch_manifest_sha256"]["D"],
            "Holdout manifest changed")
    for name,digest in freeze["output_sha256"].items():
        require(sha(freeze_dir/name)==digest,"Frozen output changed: "+name)
    rows=load(registry_path)
    hold=load(manifest_path)
    ids={m["mc3d_id"] for m in hold}
    hashes={m["structure_hash"] for m in hold}
    chem={frozenset(m["chemical_system"].split("-")) for m in hold}
    require(len(rows)==1006 and len(ids)==len(hashes)==len(chem)==21,
            "Unexpected registry or holdout size")
    require(not ids.intersection(r["material_id"] for r in rows),"Holdout ID in registry")
    require(not hashes.intersection(r["structure_hash"] for r in rows),"Holdout hash in registry")
    require(not chem.intersection(frozenset(r["elements"]) for r in rows),
            "Holdout chemical system in registry")
    # Corroborate the 399 exceptional inventory paths using atomic species.
    checks=[]; issues=[]
    for r in review["reviewed_records"]:
        path=Path(r["path"])
        try:
            require(path.is_file(),"Historical file missing")
            directory=path.parent
            expected=set(r["path_elements"])
            found={}
            if (directory/"elk.in").is_file():
                found["elk.in"]=input_species(directory/"elk.in")
            if (directory/"metadata.json").is_file():
                meta=load(directory/"metadata.json")
                species=meta.get("elk",{}).get("species_file_sha256",{})
                if isinstance(species,dict) and species and all(re.fullmatch(r"[A-Z][a-z]?",s) for s in species):
                    found["metadata_species"]=set(species)
            require(bool(found),"No parseable atomic species evidence")
            for method,el in found.items():
                require(el==expected,f"{method}: expected {sorted(expected)}, got {sorted(el)}")
                require(frozenset(el) not in chem,"Holdout chemistry overlap")
            checks.append({"path":str(path),"elements":sorted(expected),"evidence":sorted(found)})
        except Exception as e:
            issues.append({"path":str(path),"error":str(e)})
    result={"status":"PASS" if not issues else "REVIEW_REQUIRED",
            "inventory_sha256":review["inventory_sha256"],
            "review_sha256":sha(review_path),
            "registry_sha256":sha(registry_path),
            "holdout_manifest_sha256":sha(manifest_path),
            "checked_records":len(checks),"issues":issues,"checks":checks,
            "external_history_attested":True,"new_elk_executions":0,
            "scope":"Inventory paths; actual input or recorded species evidence for 399 exceptional records. Not proof against undocumented runs."}
    report=freeze_dir/"DG4_6_history_identity_check.json"
    report.write_text(json.dumps(result,indent=2)+"\n")
    print("Historical records corroborated:",len(checks),"/ 399")
    print("Issues:",len(issues),"Report:",report)
    if issues:
        for issue in issues[:20]: print(issue)
        raise SystemExit("HISTORY_IDENTITY_CHECK = REVIEW_REQUIRED; NOT REGISTERED")
    # Verify frozen point coverage and source identities.
    with (freeze_dir/"DG4_6_Batch_D_frozen_predictions.csv").open() as f:
        predictions=list(csv.DictReader(f))
    center=(.12,8.,1.2)
    canonical={p for p in product([.06,.12,.24],[6.,8.,10.],[1.,1.2,1.4])
               if sum(a!=b for a,b in zip(p,center)) in (0,1,3)}
    require(len(canonical)==15 and len(predictions)==315,"Prediction count mismatch")
    require(len({r["point_id"] for r in predictions})==315,"Duplicate prediction point IDs")
    require({r["material_id"] for r in predictions}==ids,"Prediction material mismatch")
    cifs=root/"production_collection_v2/batch_D/cifs"
    source=root/"f2_source_mc3d/cifs/mc3d-pbesol-v2-cifs"
    plan=[]
    for m in sorted(hold,key=lambda x:x["execution_priority"]):
        mid=m["mc3d_id"]
        rr=[r for r in predictions if r["material_id"]==mid]
        require(len(rr)==15 and {tuple(float(r[k]) for k in ("kdist_invA","rgkmax","eta_G")) for r in rr}==canonical,
                "Frozen point coverage mismatch: "+mid)
        require(all(r["structure_hash"]==m["structure_hash"] and r["source_sha256"]==m["source_sha256"] for r in rr),
                "Frozen identity mismatch: "+mid)
        src=(source/m["filename"]).resolve()
        require(src.is_file() and sha(src)==m["source_sha256"],"Source CIF changed: "+mid)
        for relative in ("runs","rmt_probes","material_identity"):
            dest=root/"elk_dataset"/relative/(mid+".json" if relative=="material_identity" else mid)
            require(not dest.exists(),f"Unexpected existing holdout artifact: {dest}")
        link=cifs/f'{int(m["execution_priority"]):06d}__{m["filename"]}'
        plan.append((m,src,link))
    expected={link.name for _,_,link in plan}
    if cifs.exists():
        require(not {x.name for x in cifs.iterdir()}-expected,"Unexpected Batch D input files")
    for m,src,link in plan:
        if link.exists() or link.is_symlink():
            require(link.is_symlink() and link.resolve()==src,"Existing link mismatch: "+str(link))
    cifs.mkdir(parents=True,exist_ok=True)
    for m,src,link in plan:
        if not link.is_symlink(): link.symlink_to(src)
    registration={"batch":"D","source_manifest_sha256":sha(manifest_path),
                  "history_identity_report_sha256":sha(report),
                  "frozen_predictions_sha256":sha(freeze_dir/"DG4_6_Batch_D_frozen_predictions.csv"),
                  "registered_materials":21,"expected_points":315,
                  "entries":[{"material_id":m["mc3d_id"],"source_cif":str(src),"link":str(link),
                              "source_sha256":m["source_sha256"],"structure_hash":m["structure_hash"]} for m,src,link in plan],
                  "new_elk_executions":0}
    (cifs.parent/"batch_manifest.json").write_text(json.dumps(registration,indent=2)+"\n")
    print("Batch D materials registered: 21")
    print("Expected new points: 315")
    print("New ELK executions: 0")
    print("DG4_6_HISTORY_GATE = PASS_WITHIN_DOCUMENTED_SCOPE")
    print("DG5_BATCH_D_REGISTRATION = PASS")

if __name__=="__main__":
    main()
