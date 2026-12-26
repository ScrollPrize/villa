"""Per-vertex fold geometry of a vc_fold_planes tsv row (its steps 4/5 columns), shared by fold_slice_render and
fold_label_export.
D = 0.4 arc: the fixed offset of the limbs from the fold plane (arc = the curve window RC of vc_fold_planes, 250).
derived(q, arc): the fitted model as 3D polylines (model 0: arc of radius rho = D + max(0, -hinge_c) around the hinge
  line H = X + hinge_c close over [phi_a, phi_b], limbs from its ends max(0, hinge_c) + arc long; model 1: per side the
  line through X -+ D e_v along that limb's sheet tangent, +-arc, clipped to |s| >= D/2).
planes3(q, arc): the three-plane model fitted to derived(q): in the section frame (x = the closing direction for the
  curve, e_c for limbs; y = e_v; origin X): the fold plane y = 0; the limb planes, normals (cos a, sin a) (a_A in
  [-90, 0], a_B in [0, 90] deg), at the fixed offset D: for the curve tangent to the circle of radius D around the hinge
  line (h, 0) (touching it at (h, 0) + D (cos a, sin a); the bend = that arc between them, its peak at x = h + D), for
  limbs (no hinge) through (0, -+D). Least squares of the derived curve's points (4 voxels apart) to the model polyline
  over a_A, a_B, h (limbs: a_A, a_B only) if fit, else the closed form (planes3_rows: the model's own values; the fit
  reproduces them exactly where the vertex lies between the limbs, mean distance 0.2 voxels; past the hinge line the
  derived drawing's larger enclosing radius is a drawing choice, not the model). Returns dict(a_a, a_b, peak (= h + D, voxels along the closing direction),
  observed, resid (mean distance, voxels), lines (3D polylines))."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

def frame(q):
    X=np.array([q['x'],q['y'],q['z']]);ev=np.array([q['ev_x'],q['ev_y'],q['ev_z']]);et=np.array([q['et_x'],q['et_y'],q['et_z']])
    return X,ev,np.cross(ev,et)

def derived(q,arc):
    X,ev,ec=frame(q);D=.4*arc;L=[]
    if q['model']==1:
        for a,sd in ((np.radians(q['theta_a_deg']),-1),(np.radians(q['theta_b_deg']),1)):
            t=-np.sin(a)*ec+np.cos(a)*ev;pts=X+sd*D*ev+np.linspace(-arc,arc,201)[:,None]*t;pts=pts[sd*((pts-X)@ev)>=D/2]
            if len(pts)>1:L.append(pts)
        return L
    cl=np.array([q['close_x'],q['close_y'],q['close_z']]);H=X+q['hinge_c']*cl;pa,pb=np.radians(q['phi_a_deg']),np.radians(q['phi_b_deg'])
    rho=D+max(0.,-q['hinge_c']);ph=np.linspace(pa,pb,max(2,int(np.degrees(pb-pa)/3)))
    L.append(np.array([H+rho*(np.cos(f)*cl+np.sin(f)*ev) for f in ph]));ln=max(0.,q['hinge_c'])+arc
    for f,sg in ((pa,-1),(pb,1)):
        e=H+rho*(np.cos(f)*cl+np.sin(f)*ev);t=sg*(-np.sin(f)*cl+np.cos(f)*ev);L.append(np.array([e,e+ln*t]))
    return L

def _dense(L,step=4.):
    out=[]
    for P in L:
        for a,b in zip(P[:-1],P[1:]):
            n=max(1,int(np.ceil(np.linalg.norm(b-a)/step)));out.append(a+np.linspace(0,1,n,endpoint=False)[:,None]*(b-a))
        out.append(P[-1:])
    return np.concatenate(out)

def _model2d(aA,aB,p,D,arc,curve):
    tA=np.array([np.sin(aA),-np.cos(aA)]);tB=np.array([-np.sin(aB),np.cos(aB)]);a0=np.array([0.,-D]);b0=np.array([0.,D])
    if not curve:
        return [a0+np.linspace(-arc,arc,201)[:,None]*tA,b0+np.linspace(-arc,arc,201)[:,None]*tB]
    h=p;H=np.array([h,0.]);TA=H+D*np.array([np.cos(aA),np.sin(aA)]);TB=H+D*np.array([np.cos(aB),np.sin(aB)]);Lr=max(0.,h)+arc
    ts=np.linspace(aA,aB,max(2,int(np.degrees(aB-aA)/3)));arcp=H+D*np.stack([np.cos(ts),np.sin(ts)],1)
    return [np.array([TA+Lr*tA,TA]),arcp,np.array([TB,TB+Lr*tB])]

def planes3(q,arc,fit=False):
    X,ev,ec=frame(q);D=.4*arc;curve=q['model']==0
    xa=np.array([q['close_x'],q['close_y'],q['close_z']]) if curve else ec
    P=_dense(derived(q,arc));P2=np.stack([(P-X)@xa,(P-X)@ev],1)
    if curve:x0=[np.radians(q['phi_a_deg']),np.radians(q['phi_b_deg']),q['hinge_c']]
    else:
        wrap=lambda a,lo,hi:a-np.pi if a>hi else (a+np.pi if a<lo else a)
        x0=[wrap(np.radians(q['theta_a_deg']),-np.pi/2,0),wrap(np.radians(q['theta_b_deg']),0,np.pi/2),0.]
    def res(x):
        m=_dense([np.c_[z,np.zeros(len(z))] for z in _model2d(x[0],x[1],x[2],D,arc,curve)],2.)[:,:2]
        return cKDTree(m).query(P2)[0]
    if curve and fit:
        sol=least_squares(res,x0,bounds=([-np.pi/2,0,-4*arc],[0,np.pi/2,4*arc]),diff_step=[1e-3,1e-3,1e-2]);x=sol.x
    else:
        x=np.array(x0)
    lines=[X+z[:,:1]*xa+z[:,1:2]*ev for z in _model2d(x[0],x[1],x[2],D,arc,curve)]
    return dict(a_a=np.degrees(x[0]),a_b=np.degrees(x[1]),peak=x[2]+D if curve else np.nan,observed=int(curve),resid=float(np.mean(res(x))),lines=lines)

def planes3_rows(P,arc):
    """The three-plane model of every row of a vc_fold_planes tsv in closed form (what planes3 fits; exact where the vertex
    lies between the limbs, i.e. the fit test): curve rows (model 0): a_A = phi_a, a_B = phi_b in the frame (close, e_v),
    limb normal n = cos(a) close + sin(a) e_v, limb plane through H + D n (H = X + hinge_c close: tangent to the circle of
    radius D around the hinge line), peak = hinge_c + D along close; limbs rows (model 1): the angles theta_a / theta_b
    in the frame (e_c, e_v), wrapped to [-90, 0] / [0, 90] deg, limb planes through X -+ D e_v, no close / peak (NaN).
    Returns a dict of arrays: na, pa, nb, pb (N x 3), close (N x 3), peak, observed (N)."""
    D=.4*arc;N=len(P);g=lambda k:np.stack([P[k+'_x'],P[k+'_y'],P[k+'_z']],1)
    X=np.stack([P['x'],P['y'],P['z']],1);ev=g('ev');ec=np.cross(ev,g('et'));cl=g('close');curve=P['model']==0
    wrapa=lambda a:np.where(a>0,a-np.pi,a);wrapb=lambda a:np.where(a<0,a+np.pi,a)
    aA=np.where(curve,np.radians(P['phi_a_deg']),wrapa(np.radians(P['theta_a_deg'])))
    aB=np.where(curve,np.radians(P['phi_b_deg']),wrapb(np.radians(P['theta_b_deg'])))
    xa=np.where(curve[:,None],cl,ec);na=np.cos(aA)[:,None]*xa+np.sin(aA)[:,None]*ev;nb=np.cos(aB)[:,None]*xa+np.sin(aB)[:,None]*ev
    H=X+P['hinge_c'][:,None]*cl
    pa=np.where(curve[:,None],H+D*na,X-D*ev);pb=np.where(curve[:,None],H+D*nb,X+D*ev)
    return dict(na=na,pa=pa,nb=nb,pb=pb,close=np.where(curve[:,None],cl,np.nan),peak=np.where(curve,P['hinge_c']+D,np.nan),observed=curve.astype(int))
