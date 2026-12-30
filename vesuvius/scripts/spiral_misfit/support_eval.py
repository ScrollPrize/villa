"""support_eval.py <support.bin> <arcs npz> <run dir>: per fibre the sign-support measures (min local cut, max bridge score P with
this run's calibration bounds) next to the winding solve's constraint weight and consistency, scored against the spiral misfit."""
import sys,json,uuid,numpy as np
from scipy.stats import rankdata
sup,arcs,run=sys.argv[1:4];C=json.load(open(sup+'.json'))['calibration'];lam,q=C['lambda_bound_per_voxel'],C['q_bound_per_unit_weight']
b=open(sup,'rb').read();assert b[:8]==b'VCSUPP1\0';n=int(np.frombuffer(b,np.uint64,1,8)[0]);o=16
ids=[];cut=np.empty(n);P=np.empty(n)
for k in range(n):
    ids.append(str(uuid.UUID(bytes=b[o:o+16])));m=int(np.frombuffer(b,np.uint64,1,o+16)[0]);o+=24
    a=np.frombuffer(b,np.float64,4*m,o).reshape(m,4);o+=32*m
    cut[k]=a[:,3].min() if m else 0.;P[k]=(lam*a[:,1]+q*a[:,2]).max() if m else 1.
ids=np.array(ids);s=np.argsort(ids);ids,cut,P=ids[s],cut[s],P[s]
np.savez('support/per_fibre.npz',ids=ids,cut=cut,P=P)
R=np.load(arcs);F=np.load(run+'/fiber_satisfied_fitted.npz')
sid=np.array([str(uuid.UUID(bytes=bytes(x))) for x in F['fiber_uuid']]);m=F['largest'];sid=sid[m];off=np.abs(F['mean_offset'][m])
ks=np.searchsorted(ids,sid);assert (ids[ks]==sid).all();kr=np.searchsorted(R['ids'],sid);assert (R['ids'][kr]==sid).all()
c=cut[ks];p=P[ks];w=R['eq_weight'][kr];res=R['eq_wres'][kr]/np.maximum(w,1e-12);sv=R['sign_bad'][kr]
print('fibres %d; spiral misfit >=1 turn %.3f %%, >=2 turns %.3f %%'%(len(sid),100*(off>=1).mean(),100*(off>=2).mean()))
def auc(s,y):s=s+1e-12*np.random.default_rng(0).random(len(s));r=rankdata(s);p_=y.sum();return (r[y].sum()-p_*(p_+1)/2)/(p_*(len(y)-p_))
print('\nrankings: AUC against misfit >=1 / >=2 turns')
for name,s in (('low local cut',-c),('bridge score P',p),('low winding weight',-w),('winding mean |residual|',res)):
    print('  %-26s %.3f / %.3f'%(name,auc(s,off>=1),auc(s,off>=2)))
print('\nflag rules: fibres flagged | misfit >=1 caught | misfit >=2 caught')
rules=[('cut < 2',c<2),('cut < 1',c<1),('P > 0.003',p>.003),('cut < 2 or P > 0.003',(c<2)|(p>.003)),
       ('winding weight < 2',w<2),('cut < 2 or winding weight < 2',(c<2)|(w<2)),
       ('winding |res| > 0.25',res>.25),('cut < 2 or w < 2 or |res| > 0.25',(c<2)|(w<2)|(res>.25)),('sign violation',sv>0)]
for name,f in rules:print('  %-36s %6.2f %% | %5.1f %% | %5.1f %%'%(name,100*f.mean(),100*f[off>=1].mean(),100*f[off>=2].mean()))
