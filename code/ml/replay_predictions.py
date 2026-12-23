#!/usr/bin/env python3
"""Replay frozen B3/ML and retrospective B4/B5 predictions from saved parameters.

Standard library only. No outcome labels used in prediction or comparison; no fitting or ELK calls.
The historical implementation is dg4_6_freeze.py::predict and compare_baselines.py.
This independent portable evaluator leaves the archived records unchanged.
"""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def table(path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    result = {row["point_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate point ID: {path}")
    return result

def standardize(values, mean, scale):
    return [(v - m) / s for v, m, s in zip(values, mean, scale, strict=True)]

def polynomial(values, powers):
    return [math.prod(v**p for v, p in zip(values, row, strict=True)) for row in powers]

def logistic(values, coefficients, intercept):
    x = math.fsum([intercept, *(v*c for v, c in zip(values, coefficients, strict=True))])
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)

def original(m, row):
    numerical = [float(row[n]) for n in m["features_numerical"]]
    z = standardize(numerical, m["numerical_mean"], m["numerical_scale"])
    zn = standardize(polynomial(z, m["polynomial_powers"]),
                     m["polynomial_mean"], m["polynomial_scale"])
    delta = [float(row[n])-v for n, v in zip(m["features_material"], m["material_mean"], strict=True)]
    far = [abs(d)>m["domain_z"]*max(sd, fl) for d, sd, fl in
           zip(delta, m["material_std"], m["material_floor"], strict=True)]
    novel = row["prototype_family"] not in m["seen_prototypes"]
    fallback = novel or any(far)
    x = [0.0 if nc else max(-m["clip"], min(m["clip"], d/s))
         for nc,d,s in zip(m["near_constant"], delta, m["material_scale"], strict=True)]
    guard = logistic(zn+x, m["coefficient"], m["intercept"])
    lookup = {tuple(t["configuration"]):t["p"] for t in m["B3_table"]}
    base = lookup[tuple(numerical)]
    threshold = m["B3_threshold"] if fallback else m["guard_threshold"]
    route = base if fallback else guard
    return {
        "guard_p":guard, "B3_p":base, "route_p":route, "fallback":fallback,
        "novel_prototype":novel, "far_features":";".join(n for n,b in zip(m["features_material"],far) if b),
        "threshold":threshold, "risk_flag":int(route>=threshold),
        "B3_risk_flag":int(base>=m["B3_threshold"]),
        "guard_risk_flag":int(guard>=m["guard_threshold"]),
    }

def supplemental(m, row):
    x = [float(row[n]) for n in m["features"]]
    first = m["scalers"][0]
    x = standardize(x, first["mean"], first["scale"])
    if m["polynomial_powers"] is not None:
        x = polynomial(x, m["polynomial_powers"])
        second = m["scalers"][1]
        x = standardize(x, second["mean"], second["scale"])
    p = logistic(x, m["coefficients"], m["intercept"])
    return p, int(p >= m["threshold"])

def compare(value, stored, key):
    if isinstance(value, float):
        ref = float(stored)
        if not math.isclose(value, ref, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"{key}: {value} != {ref}")
        return abs(value-ref)
    if isinstance(value, bool):
        match = str(value).lower() == stored.lower()
    else:
        match = str(value) == stored
    if not match:
        raise ValueError(f"{key}: {value} != {stored}")
    return 0.0

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional NEW CSV of replayed probabilities, flags and routing.")
    args = parser.parse_args()
    model = ROOT/"model"
    audit = ROOT/"data/analyses/model_comparison"
    features = table(model/"DG4_6_Batch_D_features.csv")
    frozen = table(model/"DG4_6_Batch_D_frozen_predictions.csv")
    supplementary = table(audit/"supplementary_predictions_before_join.csv")
    joined = table(audit/"predictions_with_outcomes.csv")
    if len(features) != 315 or not set(features)==set(frozen)==set(supplementary)==set(joined):
        raise ValueError("Holdout point IDs disagree")
    primary = json.loads((model/"DG4_6_frozen_models.json").read_text())["models"]
    extras = json.loads((audit/"baseline_fit_parameters.json").read_text())
    maxerr=0.; output=[]
    for pid,row in features.items():
        rec={"point_id":pid}
        for endpoint in ("scientific","operational"):
            v=original(primary[endpoint],row)
            for k,val in v.items():
                key=f"{endpoint}_{k}"; rec[key]=val
                maxerr=max(maxerr, compare(val,frozen[pid][key],f"{pid}/{key}"))
            for name,prob,flag in [("B3",v["B3_p"],v["B3_risk_flag"]),("ML",v["route_p"],v["risk_flag"])]:
                for key,val in [(f"{endpoint}_{name}_p",prob),(f"{endpoint}_{name}_flag",flag)]:
                    rec[key]=val
                    maxerr=max(maxerr,compare(val,supplementary[pid][key],f"{pid}/{key}"))
                    maxerr=max(maxerr,compare(val,joined[pid][key],f"{pid}/{key}"))
            for name in ("B4","B5"):
                prob,flag=supplemental(extras[endpoint][name],row)
                for key,val in [(f"{endpoint}_{name}_p",prob),(f"{endpoint}_{name}_flag",flag)]:
                    rec[key]=val
                    maxerr=max(maxerr,compare(val,supplementary[pid][key],f"{pid}/{key}"))
                    maxerr=max(maxerr,compare(val,joined[pid][key],f"{pid}/{key}"))
        output.append(rec)
    if args.output:
        if ROOT in args.output.resolve().parents:
            raise ValueError("Write outputs outside the deposited package.")
        with args.output.open("x",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)
    print(f"PASS: 315 configurations, two endpoints, four models (2520 probabilities and matching flags); original guard and routing also match.")
    print(f"Maximum absolute numerical discrepancy: {maxerr:.3e}")
    print("New ELK executions: 0; model refits: 0.")

if __name__=="__main__":
    main()
