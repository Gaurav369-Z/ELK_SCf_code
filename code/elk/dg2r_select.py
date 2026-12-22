import csv,json,tarfile,hashlib,itertools,collections,os,re
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
P=Path(__file__).resolve().parent
rows=list(csv.DictReader(open(P/'DG_2R_material_descriptors.csv'))); rows.sort(key=lambda r:r['mc3d_id']); N=len(rows)
assert N==581 and len({r['structure_hash'] for r in rows})==N
assert json.load(open(P/'DG_2R_descriptor_errors.json'))==[]
with tarfile.open(P/'DG_2R_standardized_structures.tar.gz') as t:
 geo={Path(m.name).stem:json.load(t.extractfile(m)) for m in t.getmembers() if m.isfile()}
assert set(geo)=={r['mc3d_id'] for r in rows}
Q=dict(zip(['ROCKSALT_AB','CSCL_AB','ZINCBLENDE_AB','WURTZITE_AB','CUBIC_PEROVSKITE_ABO3','ELEMENT_BCC','ELEMENT_FCC','RUTILE_OXIDE','CORUNDUM_A2O3','ELEMENT_DIAMOND','FLUORITE_ANTIFLUORITE_OXIDE'],[12,12,10,8,8,8,8,4,4,5,5]))
# Known historical materials: 24 F2 RMT pilot IDs, production Na, and F0/F1 control flags.
history=set('51848 68271 40098 47347 61206 51502 45322 11543 72503 75785 37664 49753 14001 72419 32044 51898 21788 30509 22365 6754 61931 75435 13434 23866 57514'.split())
history={'mc3d-'+x for x in history}|{r['mc3d_id'] for r in rows if r['previous_f0_f1_control']=='True'}
# Conservative near-equivalence: same composition and size, signed permutation of primitive basis,
# lengths within 2%, angles within 2 degrees, periodic species-matched site displacements <=0.08 A.
trans=[]
for perm in itertools.permutations(range(3)):
 for signs in itertools.product([-1,1],repeat=3):
  T=np.eye(3)[list(perm)]*np.array(signs)[:,None]; trans.append(T)
trans=np.array(trans)
shifts=np.array(list(itertools.product([-1,0,1],repeat=3)))
def parse(r):
 g=geo[r['mc3d_id']]; A=np.array(g['lattice']['matrix']); f=np.array([s['abc'] for s in g['sites']]); e=np.array([s['species'][0]['element'] for s in g['sites']]); assert len(e)==int(r['primitive_natoms']); return A,f,e
G=[parse(r) for r in rows]
def angles(A):
 l=np.linalg.norm(A,axis=-1); gram=A@np.swapaxes(A,-1,-2); return np.degrees(np.arccos(np.clip(gram/(l[...,None]*l[...,None,:]),-1,1)))[..., [0,0,1],[1,2,2]]
def match(i,j):
 A,f,e=G[i]; B,g,h=G[j]; bs=trans@B; la=np.linalg.norm(A,axis=1); lb=np.linalg.norm(bs,axis=2)
 ok=(np.max(np.abs(lb/la-1),axis=1)<=.02)&(np.max(np.abs(angles(bs)-angles(A)),axis=1)<=2)
 for T in trans[ok]:
  gg=g@T.T
  for anchor in np.where(h==e[0])[0]:
   d=f[:,None,:]-(gg+f[0]-gg[anchor])[None,:,:]; d-=np.rint(d)
   dist=np.min(np.linalg.norm((d[:,:,None,:]+shifts)@A,axis=-1),axis=-1); dist[e[:,None]!=h[None,:]]=1e6
   u,v=linear_sum_assignment(dist)
   if dist[u,v].max()<=.08: return float(dist[u,v].max())
 return None
by=collections.defaultdict(list)
for i,r in enumerate(rows): by[(r['standardized_formula'],r['primitive_natoms'])].append(i)
pairs=[]; parent=list(range(N)); tested=0
def root(i):
 while parent[i]!=i: i=parent[i]
 return i
for inds in by.values():
 for i,j in itertools.combinations(inds,2):
  tested+=1; d=match(i,j)
  if d is not None: pairs.append([rows[i]['mc3d_id'],rows[j]['mc3d_id'],d]); parent[root(j)]=root(i)
clusters=collections.defaultdict(list)
for i in range(N): clusters[root(i)].append(i)
rep={}; eligible=[]
for inds in clusters.values():
 # Prefer known history for development, then canonical ID; no cross-prototype quota loss silently.
 k=min(inds,key=lambda i:(rows[i]['mc3d_id'] not in history,rows[i]['mc3d_id']))
 eligible.append(k)
 for i in inds: rep[i]=k
# Equal-weight descriptor blocks, standardized per feature with clipping, RMS within block.
blocks=[['atomic_number_mean','atomic_number_max','atomic_number_std','electronegativity_mean','electronegativity_std','atomic_radius_mean','atomic_radius_std','composition_entropy'],['primitive_natoms','volume_per_atom_A3','density_g_cm3'],['reciprocal_min_invA','reciprocal_max_invA','reciprocal_anisotropy','lattice_angle_min_deg','lattice_angle_max_deg'],['nearest_neighbor_min_A','nearest_neighbor_mean_A','nearest_neighbor_std_A']]
X=[]
for b in blocks:
 a=np.array([[float(r[k]) for k in b] for r in rows]); sd=a.std(0); sd[sd<1e-10]=1; X.append(np.clip((a-a.mean(0))/sd,-4,4)/np.sqrt(len(b)))
# chemistry element fraction block uses Hellinger geometry; contributes comparable bounded weight.
comp=[json.loads(r['composition_fractions']) for r in rows]; els=sorted(set().union(*comp)); X.append(np.array([[np.sqrt(c.get(e,0)) for e in els] for c in comp]))
X=np.concatenate(X,axis=1); D=cdist(X,X)
strata=sorted({(r['prototype_family'],r['pilot_tier']) for r in rows})
key=lambda i:(rows[i]['prototype_family'],rows[i]['pilot_tier'])
chem=lambda i:rows[i]['chemical_system']
historical_chem={chem(i) for i,r in enumerate(rows) if r['mc3d_id'] in history}
# Reserve one prospective candidate per stratum, deterministic random hash order, distinct chemical systems.
# Backtrack for feasible train pool, ensuring no chemistry overlap between holdout and development.
opts={s:sorted([i for i in eligible if key(i)==s and chem(i) not in historical_chem and all(rows[j]['mc3d_id'] not in history for j in clusters[root(i)])],key=lambda i:hashlib.sha256(('DG2R_holdout_v1'+rows[i]['mc3d_id']).encode()).hexdigest()) for s in strata}
order=sorted(strata,key=lambda s:len(opts[s])); H=[]
def search(k):
 if k==len(order):
  hc={chem(i) for i in H}; avail=[i for i in eligible if chem(i) not in hc]
  return all(sum(rows[i]['prototype_family']==f for i in avail)>=q-sum(rows[j]['prototype_family']==f for j in H) for f,q in Q.items()) and all(any(key(i)==s for i in avail) for s in strata)
 for i in opts[order[k]]:
  if chem(i) in {chem(j) for j in H}: continue
  H.append(i)
  if search(k+1):return True
  H.pop()
 return False
assert search(0),[(s,len(opts[s])) for s in order]
hc={chem(i) for i in H}; pool=[i for i in eligible if chem(i) not in hc]; S=[]; rationale={}; scores={}
# Three rounds: 21 per round, with quota-aware family allocation and tier representation initially.
remaining={f:q-sum(rows[i]['prototype_family']==f for i in H) for f,q in Q.items()}
def choose(cands,why):
 assert cands
 if S: vals=D[np.ix_(cands,S)].min(1)
 else: vals=-np.linalg.norm(X[cands]-X[pool].mean(0),axis=1)
 k=max(range(len(cands)),key=lambda k:(float(vals[k]),-int(rows[cands[k]]['primitive_natoms']),rows[cands[k]]['mc3d_id']))
 i=cands[k]; S.append(i); remaining[rows[i]['prototype_family']]-=1; scores[i]=float(vals[k]); rationale[i]=why; return i
for s in strata: choose([i for i in pool if key(i)==s and i not in S and remaining[s[0]]>0],'First development round: cover prototype/tier stratum; maximize minimum descriptor distance (initial seed nearest pool centroid).')
while len(S)<63:
 choose([i for i in pool if i not in S and remaining[rows[i]['prototype_family']]>0],'Quota-constrained farthest point: maximize minimum distance to earlier development selections.')
assert not any(remaining.values()); sel=S+sorted(H,key=key); assert len(sel)==84
assert collections.Counter(rows[i]['prototype_family'] for i in sel)==Q
assert not ({chem(i) for i in S}&hc)
for i in H: rationale[i]='Reserved before model development: one per prototype/tier stratum; deterministic hash selection; chemistry absent from development and known historical IDs.'; scores[i]=None
out=[]
for rank,i in enumerate(sel,1):
 r=rows[i]; out.append(dict(execution_priority=rank,batch='ABCD'[(rank-1)//21],role='DEVELOPMENT' if rank<=63 else 'PROSPECTIVE_HOLDOUT_PENDING_HISTORY_AUDIT',**r,fps_score=scores[i],selection_reason=rationale[i],known_historical=r['mc3d_id'] in history))
nearest=D[:,sel].min(1); devnear=D[:,S].min(1)
metrics={'parent':N,'geometry_pairs_tested':tested,'near_match_pairs':len(pairs),'redundancy_clusters':sum(len(v)>1 for v in clusters.values()),'eligible_representatives':len(eligible),'selected':84,'development':63,'holdout':21,'elements_parent':len(els),'elements_selected':len(set().union(*(comp[i] for i in sel))),'elements_development':len(set().union(*(comp[i] for i in S))),'chemical_systems_selected':len({chem(i) for i in sel}),'chemical_systems_development':len({chem(i) for i in S}),'mean_parent_nearest_selected':float(nearest.mean()),'p95_parent_nearest_selected':float(np.percentile(nearest,95)),'max_parent_nearest_selected':float(nearest.max()),'mean_parent_nearest_development':float(devnear.mean()),'selected_known_historical':sum(rows[i]['mc3d_id'] in history for i in sel),'holdout_known_historical':sum(rows[i]['mc3d_id'] in history for i in H),'missing_elements':sorted(set(els)-set().union(*(comp[i] for i in sel)))}
for i in range(N): rows[i]['selection_status']='SELECTED' if i in sel else 'NEAR_MATCH_DEFERRED' if rep[i]!=i else 'DEFERRED'; rows[i]['representative_id']=rows[rep[i]]['mc3d_id']; rows[i]['nearest_selected_id']=rows[sel[int(D[i,sel].argmin())]]['mc3d_id']; rows[i]['nearest_selected_distance']=float(nearest[i])
(P/'DG2R_selection_manifest.json').write_text(json.dumps(out,indent=2)+'\n'); (P/'DG2R_coverage.json').write_text(json.dumps(metrics,indent=2)+'\n'); (P/'DG2R_redundancy_pairs.json').write_text(json.dumps(pairs,indent=2)+'\n'); (P/'DG2R_parent_audit.json').write_text(json.dumps(rows,indent=2)+'\n')
print(metrics); print('tiers',collections.Counter(rows[i]['pilot_tier'] for i in sel)); print('pairs',pairs[:15]); print('batches',[(b,collections.Counter(r['prototype_family'] for r in out if r['batch']==b)) for b in 'ABCD'])
