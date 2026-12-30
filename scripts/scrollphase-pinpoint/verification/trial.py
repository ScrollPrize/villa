"""Reference-separated simulations of one local decision. No hidden mesh in the planner."""
from __future__ import annotations

from dataclasses import dataclass
import csv
import io
import json
from pathlib import Path

import numpy as np
from scrollphase_pinpoint._repair import fit, mesh
from scrollphase_pinpoint._repair.volume import digest
from scrollphase_pinpoint.model import BIT, RANGE, plan, hidden, interior, safe


@dataclass
class Region:
    case: str
    cohort: str
    scroll: str
    winding: str
    masked: np.ndarray
    repair: np.ndarray
    guided: np.ndarray
    plate: np.ndarray
    initial: np.ndarray
    shape: tuple


def forecast(region):
    """A separate phase with no reference values. Generate a lock for the review task."""
    r = region
    p = plan(r.masked, r.repair, r.plate, r.initial, r.shape)
    q = plan(r.masked, r.repair, r.plate, r.initial, r.shape, refine=False)
    center = tuple((h-1)//2 for h in p.mask.shape)
    qc = mesh.change(r.plate, r.repair, p.mask)
    record = dict(case=r.case, cohort=r.cohort, scroll=r.scroll, winding=r.winding,
                  hidden=digest(r.masked), plate=digest(r.plate), initial=digest(r.initial),
                  guided=digest(r.guided), scope=list(r.shape), center=list(center),
                  plate_max=qc["from_plate_max"], **p.receipt())
    return p, q, record


def intersection(ref, start, normal):
    """Intersect the full line with both triangles in every cell.

    Multiple distinct crossings and no crossings both mean abstention. Edges
    shared by adjacent triangles count once. Depth is signed along the proposed
    normal. This operator is simulated and has information unavailable in use.
    """
    q = ref.astype("d")
    a, b, c, d = q[:-1,:-1], q[:-1,1:], q[1:,1:], q[1:,:-1]
    origin = np.concatenate([a, a], axis=0).reshape(-1,3)
    e1 = np.concatenate([b-a,c-a],axis=0).reshape(-1,3)
    e2 = np.concatenate([c-a,d-a],axis=0).reshape(-1,3)
    s = start - origin
    p = np.cross(normal, e2)
    det = np.einsum("ij,ij->i",e1,p)
    usable = abs(det) > 1e-10
    inv = np.divide(1., det, out=np.zeros_like(det), where=usable)
    u = np.einsum("ij,ij->i",s,p)*inv
    cc = np.cross(s,e1)
    v = (cc@normal)*inv
    depth = np.einsum("ij,ij->i",e2,cc)*inv
    sel = usable & (u>=-1e-8) & (v>=-1e-8) & (u+v<=1+1e-8) & (abs(depth)<=RANGE)
    values = depth[sel]
    if not len(values) or np.ptp(values)>1e-5:
        return None
    return float(np.mean(values))


def score(ref, run, mask):
    """Count individual reference knots. Aggregate wins at region level."""
    n = fit.normal(ref.astype("d"))[mask]
    d = run[mask].astype("d") - ref[mask]
    e = np.abs(np.einsum("ij,ij->i", n, d))
    f = np.linalg.norm(d,axis=1)
    return dict(within3=int((e<=3).sum()), over10=int((e>10).sum()),
                euclidean3=int((f<=3).sum()), sum_square=float(e@e),
                maximum=float(e.max()))


def pick(p, ref, loc):
    return intersection(ref, p.base[loc].astype("d"), p.rays[loc])


def judge(region, ref, locked=None, store=None):
    """Supply one scalar (or just one bit) only after a location is fixed.

    No choosing the better of two whole surfaces. No second attempt after a miss.
    """
    r = region
    p, q, row = forecast(r)
    if locked is not None and row != locked:
        raise ValueError("prediction changed after lock on "+r.case)
    if (not np.array_equal(r.masked, hidden(ref)) or (ref < 0).any()
            or ref.shape != (72,72,3) or not np.all(np.isfinite(ref))):
        raise ValueError("reference does not match the observed collar")
    loc = p.pin
    center = tuple(row["center"])
    t = pick(p,ref,loc)
    t0 = pick(q,ref,center)
    tc = pick(p,ref,center)
    delta = None if t is None else (+BIT if t>=0 else -BIT)
    result = []
    def save(k, a, measurement=None, rejected=""):
        if not np.array_equal(r.masked[~p.mask],a[~p.mask]):
            raise ValueError("exterior moved")
        result.append(dict(case=r.case,cohort=r.cohort,scroll=r.scroll,winding=r.winding,
                           method=k, n=int(p.mask.sum()), voxels=measurement, refused=rejected,
                           output=digest(a[p.mask]), **score(ref,a,p.mask)))
        if store is not None:
            store[k] = a

    def update(name, z, b=p, at=loc):
        if z is None or abs(z)>RANGE:
            save(name, b.base, None, "no unique in-range crossing")
            return
        try:
            a = b.apply(z,at)
        except ValueError as exc:
            save(name,b.base,z,str(exc))
            return
        save(name,a,z)

    save("guided",r.guided)
    save("repair",r.repair)
    save("auto",p.base,None,p.fallback or "")
    update("center_v1",t0,q,center)
    update("center",tc,p,center)
    update("bit",delta)
    update("inverted",None if delta is None else -delta)
    update("pin",t)
    update("minus2",None if t is None else t-2)
    update("plus2",None if t is None else t+2)
    update("center_minus2",None if tc is None else tc-2,p,center)
    update("center_plus2",None if tc is None else tc+2,p,center)
    update("center_bit",None if tc is None else (+BIT if tc>=0 else -BIT),p,center)
    # A 3-way control distinguishes an accurate trace from a move in either direction.
    update("coarse",None if t is None else (0 if abs(t)<3 else 2*delta))
    update("half_step",None if t is None else round(2*t)/2)
    return result


def write_csv(p, rows):
    f = io.StringIO()
    w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    content = f.getvalue().encode()
    if p.exists():
        if p.read_bytes() != content:
            raise ValueError("refusing to replace "+str(p))
        return
    mesh.write(p,content)
