"""Crown-apex ground truth (Ground_truths_EGJ, 2 observers) against one run folder.

  python crown_gt_eval/evaluate.py  [run folder] [out folder]  -> points.csv, gt_eval.pkl
  python crown_gt_eval/summarize.py [run folder] [out folder]  -> printed tables

Defaults: the annotated run of project_paths.py, and RESULTS/crown_gt_eval/<run name>.

wire_mm: observer point -> nearest point of the mesh (does not see sliding along a wire).
apex_mm: observer point -> one-to-one matched template crown tip (heuristic tip detector, capped at 10 mm).
*_shifted_mm: the same with the mesh moved +-4 mm along z (chance level).
"""
from gt import *
import SimpleITK as sitk, trimesh, importlib, sys, pickle, csv
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
from project_paths import ORIENTED_SCAN_ROOT, TEMPLATE_DIR, ANNOTATED_RUN, GT_EVAL_ROOT
init=importlib.import_module('06_init_template_on_image')
R=Path(sys.argv[1] if len(sys.argv)>1 else ANNOTATED_RUN).resolve(); OUT=Path(sys.argv[2]) if len(sys.argv)>2 else GT_EVAL_ROOT/R.name; OUT.mkdir(parents=True,exist_ok=True)
def to_pipe(case,P):
    folder=ORIENTED_SCAN_ROOT/case
    o=json.load(open(folder/'orientation.json'))
    if not o['z_flipped']: return P
    grid=sitk.ReadImage(str(folder/'scan.nii.gz'))
    I=np.array([grid.TransformPhysicalPointToContinuousIndex(x.tolist()) for x in P]); I[:,2]=grid.GetSize()[2]-1-I[:,2]
    return np.array([grid.TransformContinuousIndexToPhysicalPoint(i.tolist()) for i in I])
def maxhu(img,a,P):
    I=np.rint([img.TransformPhysicalPointToContinuousIndex(x.tolist()) for x in P]).astype(int)
    rad=np.maximum(np.rint(1.0/np.array(img.GetSpacing())).astype(int),1)
    return np.array([a[max(k-rad[2],0):k+rad[2]+1,max(j-rad[1],0):j+rad[1]+1,max(i-rad[0],0):i+rad[0]+1].max() for i,j,k in I])
def apexes(V0):
    """template crown-tip candidates: points whose 2.5 mm neighbourhood lies to one side"""
    key=np.rint(V0/0.35).astype(int); _,u=np.unique(key,axis=0,return_index=True); S=V0[u]; t=cKDTree(S)
    sc=np.array([np.linalg.norm(S[n].mean(0)-S[i])/2.5 for i,n in enumerate(t.query_ball_point(S,2.5))])
    keep=[];dead=np.zeros(len(S),bool)
    for i in np.argsort(-sc):
        if sc[i]<0.28: break
        if dead[i]: continue
        keep.append(i); dead[t.query_ball_point(S[i],3.0)]=True
    full=cKDTree(V0)
    return [full.query_ball_point(S[i],0.8) for i in keep]
out={}
for c in CASES:
    S=sets(c); d=R/c
    tpl=sorted(d.glob('local/*/template_local.obj'))[0].parent.name
    meshes={'local':sorted(d.glob('local/*/template_local.obj'))[0]}
    for st_,pat in (('registered',f'final/{tpl}/template_registered.obj'),('init',f'init/{tpl}/template_bent.obj')):
        if (d/pat).exists(): meshes[st_]=d/pat
    img=sitk.ReadImage(str(d/'centerlines/image_oriented.nii.gz')); a=sitk.GetArrayViewFromImage(img)
    mimg=sitk.ReadImage(str(d/'stent_mask/stent_struts.nii.gz')); m=sitk.GetArrayViewFromImage(mimg)==1
    sp=np.array(mimg.GetSpacing());D=np.array(mimg.GetDirection()).reshape(3,3);o=np.array(mimg.GetOrigin())
    mt=cKDTree(o+(np.argwhere(m)[:,::-1]*sp)@D.T)
    init.CUTOFF='auto'; ex,_=init.cutoff_excluded(d/'centerlines_stent',sp,D,o,np.zeros(3),m.shape)
    V0=np.asarray(trimesh.load(TEMPLATE_DIR/f'{tpl}.obj',force='mesh',process=False).vertices)
    apx=apexes(V0)
    rec=dict(template=tpl,napex=len(apx),obs={},mesh={})
    for who in ('observer1','observer2','top'):
        if not S[who]: continue
        grp=[g for g,v in S[who].items() for _ in v]; P=to_pipe(c,np.array([x for v in S[who].values() for _,x in v]))
        ij=np.clip(np.rint(((P-o)@D)/sp).astype(int),0,np.array(m.shape[::-1])-1)
        cut=ex[ij[:,2],ij[:,1],ij[:,0]] if ex is not None else np.zeros(len(P),bool)
        rec['obs'][who]=dict(P=P,grp=grp,hu=maxhu(img,a,P),maskd=mt.query(P)[0],cut=cut)
    for sname,f in meshes.items():
        tm=trimesh.load(f,force='mesh',process=False); X=np.asarray(tm.vertices)
        assert len(X)==len(V0),(c,sname)
        np.random.seed(0)
        surf=np.vstack([X,trimesh.sample.sample_surface(tm,200000)[0]]); t=cKDTree(surf)
        A=np.array([X[i].mean(0) for i in apx])
        res={}
        for who,ob in rec['obs'].items():
            P=ob['P']
            def match(Q):
                C=np.linalg.norm(P[:,None]-Q[None],axis=2); r,k=linear_sum_assignment(np.minimum(C,10.0))
                v=np.full(len(P),10.0); v[r]=np.minimum(C[r,k],10.0); return v
            sh=np.array([0,0,4.0])
            res[who]=dict(surf=t.query(P)[0],surf_ctl=0.5*(t.query(P+sh)[0]+t.query(P-sh)[0]),apex=match(A),apex_ctl=0.5*(match(A+sh)+match(A-sh)))
        rec['mesh'][sname]=res
    out[c]=rec
    print(c,tpl,'template apex candidates',len(apx),'| HU near GT (pipeline frame) median',{w:int(np.median(v['hu'])) for w,v in rec['obs'].items()},'cut',{w:int(v['cut'].sum()) for w,v in rec['obs'].items()},'stages',list(meshes),flush=True)
pickle.dump(out,open(OUT/'gt_eval.pkl','wb'))
with open(OUT/'points.csv','w') as fh:
    w=csv.writer(fh); w.writerow('case template stage observer group point x y z wire_mm wire_shifted_mm apex_mm apex_shifted_mm mask_mm'.split())
    for c,r in out.items():
        for s,res in r['mesh'].items():
            for who,v in res.items():
                ob=r['obs'][who]
                for i,(p,g) in enumerate(zip(ob['P'],ob['grp'])):
                    w.writerow([c,r['template'],s,'registered_files' if who=='top' else who,g,i,*p.round(2),*(round(float(v[k][i]),3) for k in ('surf','surf_ctl','apex','apex_ctl')),round(float(ob['maskd'][i]),3)])
