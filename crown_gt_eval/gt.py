import json,glob,os,re
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
G=Path(__file__).resolve().parents[2]/'DATA'/'Ground_truths_EGJ'
def load(f):
    out=[]
    for m in json.load(open(f))['markups']:
        s=1 if m.get('coordinateSystem')=='LPS' else None
        for p in m['controlPoints']:
            if p.get('positionStatus','defined')!='defined': continue
            x=np.array(p['position'],float)
            if s is None: x[:2]*=-1
            out.append((p['label'],x))
    return out
def group(name):
    n=name.lower()
    if 'apices' in n or 'apex' in n: return 'apex'
    if 'crown' in n: return 'crown'
    k=re.search(r'ring_?\s*_?0?(\d+)',n); return f'ring{int(k.group(1))}'
def sets(case):
    S={}
    for who,pat in (('observer1','Apexes selected by observer1/*.mrk.json'),('observer2','Apexes selected by observer2/*.mrk.json'),('top','*.mrk.json')):
        S[who]={}
        for f in sorted(glob.glob(glob.escape(str(G/case))+'/'+pat)):
            S[who].setdefault(group(os.path.basename(f)),[]).extend(load(f))
    return S
CASES=sorted(p.name for p in G.iterdir() if p.is_dir())
