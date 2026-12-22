#!/usr/bin/env python3
"""Verify the deposited files and selected numerical claims without ELK or model fitting."""
import argparse, ast, csv, hashlib, json, tarfile, subprocess, sys
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1024*1024),b""):
            h.update(data)
    return h.hexdigest()

def verify_files(root):
    names=set()
    for line in (root/"SHA256SUMS").read_text().splitlines():
        h,name=line.split("  ",1)
        p=PurePosixPath(name)
        assert not p.is_absolute() and ".." not in p.parts and name not in names
        assert digest(root/name)==h,name
        names.add(name)
    return names

def csv_rows(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--raw-dir",type=Path,help="Optional extracted raw-evidence folder")
args=parser.parse_args()
for name in verify_files(ROOT):
    if name.endswith(".py"):
        ast.parse((ROOT/name).read_text(encoding="utf-8-sig"),filename=name)
source=csv_rows(ROOT/"data/provenance/source_register.csv")
structure_hashes={}
for row in source:
    path=row["path"];h=row["staged_sha256"]
    if "!" in path:
        archive,member=path.split("!",1)
        assert archive=="data/standardized_structures.tar.gz"
        structure_hashes[member]=h
    else:
        assert digest(ROOT/path)==h,path
seen=set()
with tarfile.open(ROOT/"data/standardized_structures.tar.gz","r:gz") as t:
    for m in t:
        assert m.isfile() and m.name not in seen
        assert hashlib.sha256(t.extractfile(m).read()).hexdigest()==structure_hashes[m.name],m.name
        seen.add(m.name)
assert seen==set(structure_hashes) and len(seen)==581
assert digest(ROOT/"code/elk/f0_parent/elk_f0_updated.py")=="3fc7a148dbe48c0c77f0d45b337ae1458490dcde690787d2a9395fb7031c3364"
freeze=json.loads((ROOT/"model/DG4_6_freeze_manifest.json").read_text())
for name,h in freeze["code_sha256"].items():
    assert digest(ROOT/"code/ml"/name)==h,name
for name,h in freeze["output_sha256"].items():
    assert digest(ROOT/"model"/name)==h,name
for name,h in freeze["source_hashes"].items():
    if name!="post_execution_metadata.json":
        assert digest(ROOT/"model"/name)==h,name
for key,name,folder in [
    ("DG4_3","DG4_3_baseline_report.json","numerical_baselines"),
    ("splits","DG4_3_group_splits.json","numerical_baselines"),
    ("DG4_5G","DG4_5G_report.json","safeguards"),
    ("route","DG4_5G_route_policy_report.json","safeguards"),
    ("DG3_4A","DG3_4A_final_development_audit.json","campaign_audit")]:
    assert digest(ROOT/"data/development"/folder/name)==freeze["source_reports"][key]
print("PASS: release checksums, 581 structure hashes, source and model/freeze hashes, Python syntax.")
if args.raw_dir:
    raw=args.raw_dir.resolve()
    verify_files(raw)
    register=csv_rows(raw/"RAW_FILE_REGISTER.csv")
    canonical={r["point_id"] for r in csv_rows(ROOT/"data/analyses/energy/canonical_energy_audit.csv")}
    for arch in ("canonical_elk_evidence.tar.gz","historical_reference_evidence.tar.gz"):
        want={r["member"]:r for r in register if r["archive"]==arch}
        seen=set()
        with tarfile.open(raw/arch,"r:gz") as t:
            for m in t:
                assert m.isfile() and m.name in want and m.name not in seen
                r=want[m.name];data=t.extractfile(m).read()
                assert hashlib.sha256(data).hexdigest()==r["staged_sha256"],m.name
                if r["treatment"]=="byte_identical":
                    assert r["original_sha256"]==r["staged_sha256"]
                elif r["treatment"]=="species_path_only":
                    assert m.name.endswith("/elk.in") and b"./species/" in data
                else:raise AssertionError(r["treatment"])
                seen.add(m.name)
        assert seen==set(want)
        counts=Counter(n.split("/",1)[0] for n in seen)
        if arch.startswith("canonical"):
            assert set(counts)==canonical and set(counts.values())=={7}
        else:
            counts=Counter(n.rsplit("/",1)[0] for n in seen)
            assert len(counts)==12 and set(counts.values())=={9}
    print("PASS: raw archive member hashes, 1260 canonical points and 12 historical probes.")
else:
    print("Raw evidence not checked (use --raw-dir to include it).")

import csv,json,hashlib,math
from pathlib import Path
from collections import Counter,defaultdict
r=ROOT
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with (r/p).open(newline='') as f:return list(csv.DictReader(f))
cand=rows("data/selection/candidate_descriptors_581.csv");sel=rows("data/selection/selected_84.csv")
a=rows("data/analyses/energy/canonical_energy_audit.csv");d=rows("data/analyses/model_comparison/predictions_with_outcomes.csv")
exe=rows("data/analyses/execution/execution_audit.csv")
assert len(cand)==581 and len(sel)==84 and len(a)==1260 and len(d)==315 and len(exe)==1260
assert len({x["point_id"] for x in a})==1260 and len({x["point_id"] for x in d})==315
assert Counter(x["batch"] for x in sel)==dict.fromkeys("ABCD",21)
assert Counter(x["label"] for x in a)=={"SCF_SUCCESS":1014,"SCF_FAILURE":199,"UNRESOLVED":47}
assert not ({x["chemical_system"] for x in a if x["batch"]=="D"} & {x["chemical_system"] for x in a if x["batch"]!="D"})
assert {x["point_id"] for x in a if x["batch"]=="D"}=={x["point_id"] for x in d}
truth={x["point_id"]:x["label"] for x in a}
assert all(truth[x["point_id"]]==(x["scientific_label"] or "UNRESOLVED") for x in d)
assert all(truth[x["point_id"]]==(x["scientific_label"] or "UNRESOLVED") for x in exe)
base=json.loads((r/"data/provenance/raw_freeze_checks.json").read_text())
assert sha(r/"model/DG4_6_frozen_models.json")==base["frozen_model_sha256"]
assert sha(r/"model/DG4_6_Batch_D_frozen_predictions.csv")==base["frozen_prediction_sha256"]
# Matched factorial corners; group by material and kdist; use the actual two corner kdist values.
by={(x["material_id"],float(x["kdist"]),float(x["R"]),float(x["eta"])):x for x in a}
assert len(by)==1260
sel_batch={x["mc3d_id"]:x["batch"] for x in sel}
def flag(x,kind):return x[kind].lower()=="true"
for label,keep,expected in [('ABC',lambda x:x!='D',(54.761904761904766,63.49206349206349)),('D',lambda x:x=='D',(35.714285714285715,50.0))]:
    contrasts=defaultdict(list); recovery=[]
    for mid,b in sel_batch.items():
        if not keep(b):continue
        for k in (.06,.24):
            for kind in ("success","clean"):
                def delta(R):return int(flag(by[mid,k,R,1.4],kind))-int(flag(by[mid,k,R,1.0],kind))
                contrasts[kind].append(delta(10.)-delta(6.))
            lo=by[mid,k,10.,1.0];hi=by[mid,k,10.,1.4]
            if lo['label']=='SCF_FAILURE':recovery.append(hi['label']=='SCF_SUCCESS')
    values=[100*sum(contrasts[k])/len(contrasts[k]) for k in ("success","clean")]
    assert all(math.isclose(x,y,abs_tol=1e-9) for x,y in zip(values,expected))
    print(label,"interaction (primary / clean):",*[round(v,4) for v in values],"recovery",sum(recovery),"/",len(recovery))
# Group equal scores before accumulating precision increments (tie-correct average precision).
def ap(pairs):
    group=defaultdict(list)
    for score,y in pairs:group[score].append(y)
    pos=sum(y for _,y in pairs);tp=n=0.;value=0.
    for score in sorted(group,reverse=True):
        ys=group[score];hits=sum(ys);tp+=hits;n+=len(ys)
        value+=(hits/pos)*(tp/n)
    return value
resolved=[x for x in d if x["scientific_label"] in ("SCF_SUCCESS","SCF_FAILURE")]
for name,expected in [('B3',(0.5504109756192697,45,69)),('ML',(0.6905259506678674,50,46))]:
    pairs=[(float(x[f"scientific_{name}_p"]),x["scientific_label"]=="SCF_FAILURE") for x in resolved]
    value=ap(pairs)
    tp=sum(x["scientific_label"]=="SCF_FAILURE" and int(x[f"scientific_{name}_flag"]) for x in resolved)
    fp=sum(x["scientific_label"]=="SCF_SUCCESS" and int(x[f"scientific_{name}_flag"]) for x in resolved)
    assert math.isclose(value,expected[0],abs_tol=1e-9) and (tp,fp)==expected[1:]
    print(name,"AP",round(value,6),"TP",tp,"FP",fp)
total=sum(float(x["seconds"]) for x in exe)
bad=sum(float(x["seconds"]) for x in exe if x["scientific_label"]!="SCF_SUCCESS")
assert math.isclose(100*bad/total,84.39203837194185,abs_tol=1e-6)
print("Recorded non-success time %:",round(100*bad/total,6))
print("PASS: dataset linkage, primary/clean interaction, original frozen model and prediction digests, AP, confusion counts and cost share.")
subprocess.run([sys.executable, str(ROOT / "code/ml/replay_predictions.py")], check=True)
print("New ELK executions: 0; model refits: 0.")
