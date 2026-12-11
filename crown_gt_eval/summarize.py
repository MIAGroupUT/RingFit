import pickle,numpy as np,csv,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from project_paths import ANNOTATED_RUN, GT_EVAL_ROOT
RUN=Path(sys.argv[1] if len(sys.argv)>1 else ANNOTATED_RUN).resolve(); OUT=Path(sys.argv[2]) if len(sys.argv)>2 else GT_EVAL_ROOT/RUN.name
from gt import *
from scipy.optimize import linear_sum_assignment
out=pickle.load(open(OUT/'gt_eval.pkl','rb'))
def f(v,t=(1,2,3)): return f"n={len(v):4d} med {np.median(v):.2f} p95 {np.percentile(v,95):5.2f} "+' '.join(f"<{x}mm {100*(v<x).mean():4.0f}%" for x in t)
print('== INTER-OBSERVER (one-to-one match, observer2 -> observer1, same groups: crown+ring1 or apex)')
allio=[]
for c,r in out.items():
    E,L=r['obs']['observer2'],r['obs']['observer1']
    C=np.linalg.norm(E['P'][:,None]-L['P'][None],axis=2);i,j=linear_sum_assignment(C);d=C[i,j];allio.append(d);print(f'{c:24s}',f(d))
print('pooled',f(np.concatenate(allio)))
for who in ('observer1','observer2','top'):
    v=np.concatenate([r['obs'][who]['maskd'] for r in out.values()]); print(f'== step-05 mask distance at {who} points:',f(v,(0.5,1,1.5)))
print('per case mask coverage (observer1, within 1mm):',{c[:12]:round(float((r['obs']['observer1']['maskd']<1).mean()),2) for c,r in out.items()})
for key in ('surf','apex'):
    for who in ('observer1','observer2'):
        print(f'\n== {key} {who} POOLED')
        for s in ('init','registered','local'):
            v=np.concatenate([r['mesh'][s][who][key] for r in out.values()]); k=np.concatenate([r['mesh'][s][who][key+'_ctl'] for r in out.values()])
            print(f'{s:11s}',f(v),f'| shifted control med {np.median(k):.2f} <2mm {100*(k<2).mean():.0f}%')
        print(' per case, local:')
        for c,r in out.items():
            v=r['mesh']['local'][who][key];k=r['mesh']['local'][who][key+'_ctl']
            print(f'  {c:24s}',f(v),f'| ctl <2mm {100*(k<2).mean():.0f}% | med init {np.median(r["mesh"]["init"][who][key]):.2f} reg {np.median(r["mesh"]["registered"][who][key]):.2f}')
print('\n== by ring group, observer1, local (surface distance), by family')
for fam in ('GEC','ME'):
    g={}
    for c,r in out.items():
        if not c.startswith(fam): continue
        for gn,d,a in zip(r['obs']['observer1']['grp'],r['mesh']['local']['observer1']['surf'],r['mesh']['local']['observer1']['apex']): g.setdefault(gn,[]).append((d,a))
    for k in sorted(g): v=np.array(g[k]);print(f'{fam:4s}{k:6s} surf',f(v[:,0]),f'| apex med {np.median(v[:,1]):.2f}')
q={r['case']:float(r['f1@1.5mm']) for r in csv.DictReader(open(RUN/'batch_quality_all.csv')) if r['stage']=='local'}
x=[q[c] for c in out]; y=[100*np.mean(np.r_[r['mesh']['local']['observer1']['surf']]<2) for r in out.values()]
print('\nF1 vs % GT within 2mm:',[(c[:14],round(a,2),round(b)) for c,a,b in zip(out,x,y)],'pearson',round(float(np.corrcoef(x,y)[0,1]),2))
v=[]
for c,r in out.items():
    T=r['obs']['top']['P'];L=r['obs']['observer1']['P'];C=np.linalg.norm(L[:,None]-T[None],axis=2);i,j=linear_sum_assignment(C);v.append(C[i,j])
print('top-level registered points vs observer1 (1:1):',f(np.concatenate(v)))
