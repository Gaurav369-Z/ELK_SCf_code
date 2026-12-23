#!/usr/bin/env python3
"""DG4.2: paired numerical effects; no ELK execution, no model fitting.
Usage: python3 dg4_2_statistics.py ml_development_v1
   or: python3 dg4_2_statistics.py DG4_1_ML_development_dataset.tar.gz
"""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("--output", type=Path, default=Path("DG4_2_statistical_report.json"))
args = parser.parse_args()
if args.source.is_dir():
    def read(name):
        return (args.source / name).read_bytes()
else:
    archive = tarfile.open(args.source, "r:gz")
    def read(name):
        with archive.extractfile(name) as f:
            return f.read()

manifest = json.loads(read("DG4_1_dataset_manifest.json"))
assert manifest["status"] == "PASS"
for name, digest in manifest["output_sha256"].items():
    assert hashlib.sha256(read(name)).hexdigest() == digest, name
a = pd.read_csv(io.BytesIO(read("development_all_945.csv")))
l = pd.read_csv(io.BytesIO(read("development_labeled_910.csv")))
mat = pd.read_csv(io.BytesIO(read("development_materials_63.csv")))
post = pd.DataFrame(json.loads(read("post_execution_metadata.json")))
pd.testing.assert_frame_equal(
    a[a.target_scf_success.notna()].reset_index(drop=True), l, check_dtype=False)
assert a.point_id.is_unique and post.point_id.is_unique
assert set(a.point_id) == set(post.point_id)
assert len(a) == 945 and len(l) == 910 and len(mat) == 63
assert a.material_id.nunique() == 63 and a.chemical_system.nunique() == 60
assert a.target_scf_success.value_counts().to_dict() == {1.0:765, 0.0:145}
assert a.target_scf_success.isna().sum() == 35
features = sum(manifest["feature_blocks"].values(), [])
assert len(set(features)) == len(features) == 34
assert np.isfinite(a[features].to_numpy()).all()
assert (a.groupby("material_id").size() == 15).all()
canonical = {p for p in product([.06,.12,.24],[6,8,10],[1,1.2,1.4])
             if sum(x!=y for x,y in zip(p,[.12,8,1.2])) in [0,1,3]}
assert all(set(map(tuple,g[["kdist_invA","rgkmax","eta_G"]].to_numpy())) == canonical
           for _,g in a.groupby("material_id"))
assert (a.groupby("material_id")[manifest["feature_blocks"]["C"]+
        manifest["feature_blocks"]["S"]+["rmt_avg_bohr"]].nunique()==1).all().all()
pd.testing.assert_frame_equal(
    a[mat.columns].drop_duplicates().sort_values("material_id").reset_index(drop=True),
    mat.sort_values("material_id").reset_index(drop=True), check_dtype=False)
assert (a.target_operational_success == a.target_scf_success.eq(1).astype(int)).all()
assert (a.is_censored == a.target_scf_success.isna().astype(int)).all()
j = a.merge(post,on=["point_id","material_id"],validate="one_to_one")
assert len(j)==945
assert (j.is_clean_success == (j.target_scf_success.eq(1)&j.raw_status.eq("SUCCESS_CLEAN")).astype(int)).all()
assert (j.loc[j.target_scf_success.eq(0),"execution_class"]=="FAILED_SCF_MAX").all()
assert (j.loc[j.target_scf_success.eq(1),"execution_class"]=="SCF_SUCCESS").all()

# Resample chemical systems, retaining all rows and the original within-group pairs.
# Point estimates weight paired observations equally; bootstrap replicates retain multiplicities.
groups=sorted(a.chemical_system.unique())
seed=20261207
n_boot=20000
rng=np.random.default_rng(seed)
weights=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=n_boot)

def estimate(d,col):
    q=d.groupby("chemical_system")[col].agg(["sum","count"]).reindex(groups,fill_value=0)
    denom=weights@q["count"].to_numpy()
    numer=weights@q["sum"].to_numpy()
    vals=numer[denom>0]/denom[denom>0]
    return {"n_pairs":int(d[col].count()),"difference":float(d[col].mean()),
            "bootstrap_95_percentile_interval":np.quantile(vals,[.025,.975]).tolist()}

corn=a[a.kdist_invA.isin([.06,.24]) & a.rgkmax.isin([6,10]) & a.eta_G.isin([1,1.4])]
w=corn.pivot(index=["chemical_system","material_id","kdist_invA","rgkmax"],
             columns="eta_G",values="target_scf_success").reset_index()
w["delta_op"]=w[1.4].fillna(0)-w[1.0].fillna(0)
w["delta_res"]=w[1.4]-w[1.0]
w["delta_lower"]=w[1.4].fillna(0)-w[1.0].fillna(1)
w["delta_upper"]=w[1.4].fillna(1)-w[1.0].fillna(0)

def paired_summary(d):
    return {"operational":estimate(d,"delta_op"),"both_labels_resolved":estimate(d,"delta_res"),
            "unknown_binary_outcome_bounds":[float(d.delta_lower.mean()),float(d.delta_upper.mean())]}

z=w.pivot(index=["chemical_system","material_id","kdist_invA"],columns="rgkmax",
          values=["delta_op","delta_res","delta_lower","delta_upper"])
d=pd.DataFrame({"delta_op":z["delta_op"][10]-z["delta_op"][6],
                "delta_res":z["delta_res"][10]-z["delta_res"][6],
                "delta_lower":z["delta_lower"][10]-z["delta_upper"][6],
                "delta_upper":z["delta_upper"][10]-z["delta_lower"][6]}).reset_index()

v=corn.pivot(index=["chemical_system","material_id","rgkmax","eta_G"],
             columns="kdist_invA",values="target_scf_success").reset_index()
v["delta_op"]=v[.24].fillna(0)-v[.06].fillna(0)
v["delta_res"]=v[.24]-v[.06]
v["delta_lower"]=v[.24].fillna(0)-v[.06].fillna(1)
v["delta_upper"]=v[.24].fillna(1)-v[.06].fillna(0)

def count(g):
    return {"attempts":len(g),"success":int(g.target_scf_success.eq(1).sum()),
            "failure":int(g.target_scf_success.eq(0).sum()),"unresolved":int(g.is_censored.sum())}

r10=w[w.rgkmax==10]
def label(y):
    return "unresolved" if pd.isna(y) else ("success" if y==1 else "failure")
transitions={}
for _,r in r10.iterrows():
    k=f"{label(r[1.0])} -> {label(r[1.4])}"
    transitions[k]=transitions.get(k,0)+1

corr=mat[manifest["feature_blocks"]["C"]+manifest["feature_blocks"]["S"]].corr(method="spearman").abs()
corr_pairs=[{"feature_1":x,"feature_2":y,"absolute_spearman":float(corr.loc[x,y])}
            for i,x in enumerate(corr.columns) for y in corr.columns[:i] if corr.loc[x,y]>=.95]
report={
    "stage":"DG4_2","source_hashes":manifest["output_sha256"],"status":"PASS",
    "materials":63,"chemical_systems":60,"design_points":945,"resolved":910,
    "bootstrap":{"seed":seed,"replicates":n_boot,"group":"chemical_system",
        "method":"percentile cluster bootstrap; paired-observation weighted estimates"},
    "eta_effect_R6":paired_summary(w[w.rgkmax==6]),
    "eta_effect_R10":paired_summary(r10),
    "eta_R_interaction_R10_minus_R6":paired_summary(d),
    "coarser_kdist_effect":paired_summary(v),
    "eta_R10_transitions":transitions,
    "by_rgkmax":{str(k):count(g) for k,g in a.groupby("rgkmax")},
    "by_kdist":{str(k):count(g) for k,g in a.groupby("kdist_invA")},
    "by_eta":{str(k):count(g) for k,g in a.groupby("eta_G")},
    "by_prototype":{k:{"materials":int(g.material_id.nunique()),**count(g)} for k,g in a.groupby("prototype_family")},
    "by_material":[{"material_id":mid,"formula":g.formula.iloc[0],**count(g)} for mid,g in a.groupby("material_id")],
    "materials_with_confirmed_failure":int(a.groupby("material_id").target_scf_failure.sum().gt(0).sum()),
    "material_failure_counts_at_R10":{str(int(k)):int(v) for k,v in a[a.rgkmax==10].groupby("material_id").target_scf_failure.sum().value_counts().sort_index().items()},
    "highly_correlated_material_features":corr_pairs,
    "limitations":["Exploratory development data, not independent validation.",
      "Bootstrap intervals quantify resampling variability across selected chemical systems, not universal population inference.",
      "Unresolved records retain null SCF target; operational non-success is distinct.",
      "Unknown-outcome bounds are sensitivity bounds, not confidence intervals.",
      "No energy accuracy, causality of warning tags, or cost savings established."],
    "new_elk_executions":0,"model_training_performed":False}
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
print("DG4_2_STATUS = PASS")
for k in ["eta_effect_R6","eta_effect_R10","eta_R_interaction_R10_minus_R6","coarser_kdist_effect"]:
    print(k,json.dumps(report[k]))
print("Report:",args.output.resolve())
