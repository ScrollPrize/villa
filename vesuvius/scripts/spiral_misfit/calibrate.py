"""calibrate.py <arcs npz> <run dir> <arcs dump>: one calibrated number per fibre, p = P(|spiral offset| >= 1 turn | solve-side features),
from a plain logistic regression (no class weights, no subsampling) over features.py. Out-of-fold calibration and threshold tables, then the
model fitted on every spiral fibre and applied to every graph fibre -> core/misfit_p.npz (ids, p) and core/misfit_model.json."""
import sys,uuid,json,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from features import load
feat,ids=load(sys.argv[1],sys.argv[3]);F=np.load(sys.argv[2]+'/fiber_satisfied_fitted.npz')
sid=np.array([str(uuid.UUID(bytes=bytes(x))) for x in F['fiber_uuid']]);m=F['largest'];sid=sid[m];off=np.abs(F['mean_offset'][m]);kr=np.searchsorted(ids,sid)
names=[(g,k) for g in feat for k in feat[g]];Xall=np.stack([feat[g][k] for g,k in names],1);X=Xall[kr];y1,y2=off>=1,off>=2
def model():return LogisticRegression(max_iter=5000,C=1.0)
p=np.zeros(len(kr))
for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y1):
    sc=StandardScaler().fit(X[tr]);mdl=model().fit(sc.transform(X[tr]),y1[tr]);p[te]=mdl.predict_proba(sc.transform(X[te]))[:,1]
print('spiral fibres %d; misfit >=1 %.4f %%, >=2 %.4f %%; out-of-fold AUC %.3f / %.3f'%(len(kr),100*y1.mean(),100*y2.mean(),roc_auc_score(y1,p),roc_auc_score(y2,p)))
print('mean predicted p %.4f %% vs observed rate %.4f %%'%(100*p.mean(),100*y1.mean()))
print('\ncalibration (out of fold): p bin | share of fibres | mean predicted p | observed misfit >=1 | observed >=2')
edges=[0,1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,.1,.3,1.0001]
for lo,hi in zip(edges[:-1],edges[1:]):
    s=(p>=lo)&(p<hi)
    if s.any():print('  %-16s %7.3f %% | %8.4f %% | %8.4f %% | %8.4f %%'%(f'[{lo:g}, {min(hi,1):g})',100*s.mean(),100*p[s].mean(),100*y1[s].mean(),100*y2[s].mean()))
print('\nthreshold: flag p >= t | share flagged | misfit >=1 caught | >=2 caught | precision (flagged that are >=1 off)')
for t in (1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,.1):
    f=p>=t;print('  t = %-7g %7.3f %% | %5.1f %% | %5.1f %% | %6.2f %%'%(t,100*f.mean(),100*f[y1].mean(),100*f[y2].mean(),100*y1[f].mean() if f.any() else 0))
sc=StandardScaler().fit(X);mdl=model().fit(sc.transform(X),y1);P=mdl.predict_proba(sc.transform(Xall))[:,1]
np.savez('core/misfit_p.npz',ids=ids,p=P)
json.dump({'target':'P(|spiral offset| >= 1 turn), spiral run x_gen2_z18k_60k_anneal_pin, winding run 061f3b4d','features':[f'{g}: {k}' for g,k in names],
           'mean':sc.mean_.tolist(),'scale':sc.scale_.tolist(),'coef':mdl.coef_[0].tolist(),'intercept':float(mdl.intercept_[0])},open('core/misfit_model.json','w'),indent=1)
print('\nstandardized coefficients (log-odds per standard deviation):')
for (g,k),c in sorted(zip(names,mdl.coef_[0]),key=lambda x:-abs(x[1])):print('  %-36s %+.2f'%(f'{g}: {k}',c))
print('graph fibres scored %d; p quantiles 50 / 90 / 99 / 99.9 %%: %s'%(len(P),' / '.join('%.2g'%q for q in np.percentile(P,[50,90,99,99.9]))))
