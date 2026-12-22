#!/usr/bin/env python3
"""Post-hoc development comparison: branch-specific thresholds, not a holdout test."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from dg4_3_baselines import prob_metrics,hard_metrics,save_json,sha
from dg4_5g_safeguards import bootstrap

def main():
    ap=argparse.ArgumentParser();ap.add_argument('output',type=Path);o=ap.parse_args().output
    r=json.loads((o/'DG4_5G_report.json').read_text());res={'method':'Use guarded model probability and its independently inner-selected threshold inside domain; B3 probability and B3 inner-selected threshold outside. Post-hoc policy comparison on development data.','targets':{}}
    for target in ['scientific','operational']:
        res['targets'][target]={}
        for scheme in ['group','prototype']:
            f=o/f'{target}_{scheme}_oof.csv';assert sha(f.read_bytes())==r['output_sha256'][f.name];d=pd.read_csv(f)
            d['route_p']=np.where(d.fallback,d.B3_p,d.guard_p);d['route_h']=np.where(d.fallback,d.B3_h,d.guard_h)
            q={**prob_metrics(d.y,d.route_p),**hard_metrics(d.y,d.route_h),'fallback_points':int(d.fallback.sum()),'fallback_materials':int(d.loc[d.fallback,'material_id'].nunique())}
            if scheme=='group':q['paired_vs_B3']=bootstrap(d,'route','B3')
            else:assert d.fallback.all() and np.array_equal(d.route_p,d.B3_p) and np.array_equal(d.route_h,d.B3_h)
            p=o/f'{target}_{scheme}_route_oof.csv';d.to_csv(p,index=False);q['output_sha256']=sha(p.read_bytes());res['targets'][target][scheme]=q
            print(target,scheme,q,flush=True)
    save_json(o/'DG4_5G_route_policy_report.json',res)
if __name__=='__main__':main()
