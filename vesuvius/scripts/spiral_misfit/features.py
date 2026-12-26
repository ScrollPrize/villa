"""features.py: solve-side per-fibre features for the misfit predictor (predict.py, calibrate.py): attachment, constraint weight, constraint mismatch."""
import numpy as np

def load(arcs,dump):
    """Per graph fibre (arcs ids order): {group: {name: values}}, and the ids."""
    R=np.load(arcs);ids=R['ids'];n=len(ids);D=np.load(dump)
    def cut(v):return np.frombuffer(open(f'wcut/cut-{v}','rb').read(),np.float64,n,16)
    b=open('core/met-eq','rb').read();o=24;level=np.zeros(n)
    for _ in range(int(np.frombuffer(b,np.uint64,1,16)[0])):
        k=float(np.frombuffer(b,np.float64,1,o)[0]);g=int(np.frombuffer(b,np.uint64,1,o+8)[0]);o+=16
        level=np.where((np.frombuffer(b,np.int64,n,o)<0)&(level<k),k,level);o+=8*n+16*g
    S=np.load('support/per_fibre.npz');ks=np.minimum(np.searchsorted(S['ids'],ids),len(S['ids'])-1);hs=S['ids'][ks]==ids
    a,bb,t,wt,r=(D['eq_'+k] for k in ('a','b','t','wt','r'));met=r==0;t=np.abs(t);cls=np.where(t==0,0,np.where(t<=1.5,1,2))
    metw=[np.bincount(a[met],wt[met]*(cls[met]==q),minlength=n)+np.bincount(bb[met],wt[met]*(cls[met]==q),minlength=n) for q in range(3)]
    L=np.log1p;ew=R['eq_weight'];sw=R['sign_weight']
    feat={'attachment':{'core level k':level,'local cut met-eq':cut('met-eq'),'local cut met':cut('met'),'local cut all':cut('all'),
                        'sign-support cut':np.where(hs,S['cut'][ks],0.),'bridge score P':np.where(hs,S['P'][ks],1.)},
          'weight':{'log eq weight':L(ew),'log sign weight':L(sw),'log eq arcs':L(R['eq_arcs']),'log met same':L(metw[0]),'log met next':L(metw[1]),'log met far':L(metw[2])},
          'mismatch':{'eq mean |res|':R['eq_wres']/np.maximum(ew,1e-12),'eq weight off share':R['eq_bad_weight']/np.maximum(ew,1e-12),
                      'sign weight off share':R['sign_bad_weight']/np.maximum(sw,1e-12),'log eq arcs off':L(R['eq_bad']),'sign violations':R['sign_bad'],
                      'shift cost':np.minimum(R['eq_shift_plus']+R['sign_shift_plus'],R['eq_shift_minus']+R['sign_shift_minus'])}}
    feat={g:{k:np.nan_to_num(np.asarray(v,float),nan=0.,posinf=1e6,neginf=-1e6) for k,v in d.items()} for g,d in feat.items()}
    return feat,ids
