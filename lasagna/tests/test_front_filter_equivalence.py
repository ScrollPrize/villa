"""Independent dense oracle for the exact front filter and its reusable witness rays."""
import numpy as np
import pytest

from lasagna import mesh_integrity as mesh


def _dense_fan(tri, owners, axis, minus, plus, volume, origin, roi, threshold, native, envelope):
    """Check every half-box and every intersected native layer, without early probes."""
    axes = [d for d in range(3) if d != axis] + [axis]
    data = volume.transpose(tuple(2-k for k in axes))
    low_roi, high_roi = (np.asarray(v)[axes]-origin[axes] for v in roi)
    valid = np.ones(len(minus), bool)
    paper, air = max(threshold, native+.5), min(threshold, native)
    tiling = np.array([[0.,0.], [.5,0.], [0.,.5], [.5,.5]])
    for points, owner in zip(tri, owners):
        pts = (points-origin)[:,axes]
        uv, z = pts[:,:2], pts[:,2]
        a,b = uv[1]-uv[0], uv[2]-uv[0]
        det = a[0]*b[1]-a[1]*b[0]
        if abs(det) <= 1.e-8:
            valid[owner] = False
            continue
        dz1,dz2 = z[1]-z[0], z[2]-z[0]
        du, dv = (dz1*b[1]-dz2*a[1])/det, (a[0]*dz2-b[0]*dz1)/det
        low, high = np.floor(2*uv.min(0)).astype(int), np.ceil(2*uv.max(0)).astype(int)
        for ix in range(low[0], high[0]):
            for iy in range(low[1], high[1]):
                corners = .5*np.array([ix,iy]) + tiling
                def outside(p, q):
                    d = q-p
                    return np.all((d[0]*(corners[:,1]-p[1])-d[1]*(corners[:,0]-p[0]))*np.sign(det)<0)
                if any(outside(p, q) for p, q in zip(uv,np.roll(uv,-1,axis=0))):
                    continue
                heights = z[0]+(corners[:,0]-uv[0,0])*du+(corners[:,1]-uv[0,1])*dv
                left,right = np.clip((heights.min(),heights.max()),z.min(),z.max())
                if envelope is not None:
                    left += envelope[0][owner]
                    right += envelope[1][owner]
                x,y = np.floor(corners[0]).astype(int)
                u,v = (corners - np.array([x,y])).T
                w = np.stack(((1-u)*(1-v), u*(1-v), (1-u)*v, u*v),axis=-1)
                first = int(np.floor(left+minus[owner]-.5))
                last  = int(np.ceil(right+plus[owner]+.5))
                for k in range(first,last):
                    lower = np.array([x,y,k])
                    if (lower < 0).any() or (lower+1 >= data.shape).any() or (lower < low_roi).any() or (lower+1 >= high_roi).any():
                        valid[owner] = False
                        continue
                    cube = np.stack([data[x+i,y+j,k:k+2] for i,j in ((0,0),(1,0),(0,1),(1,1))])
                    if np.any(cube==0):
                        valid[owner] = False
                    grid = w @ cube
                    gradient = grid[:,1]-grid[:,0]
                    def values(lo,hi):
                        begin, end = max(0.,lo-k), min(1.,hi-k)
                        if begin>end:
                            return None
                        a, b = grid[:,0]+begin*gradient, grid[:,0]+end*gradient
                        return min(a.min(),b.min()), max(a.max(),b.max())
                    span = values(left,right)
                    if span and span[0]<=paper:
                        valid[owner] = False
                    for sign, offset in ((-1,minus[owner]),(1,plus[owner])):
                        slab = values(left+offset-.5,right+offset+.5)
                        bridge = values(left+min(0.,offset-.5),right+max(0.,offset+.5))
                        if (slab and slab[1]>air) or (bridge and bridge[0]<=paper<=bridge[1] and (sign*gradient).max()>0):
                            valid[owner] = False
    return valid


@pytest.mark.parametrize("axis", (0,1,2))
@pytest.mark.parametrize("expanded", (False,True))
def test_accelerated_fans_match_all_native_half_cells(axis, expanded):
    # Nine small material patches: valid, unknown, dark, wrong air, nonmonotone,
    # degenerate, outside ROI, repeated owner and a late off-centre failed cell.
    bounds = 36
    planes = np.full((bounds,bounds,18),30,np.uint8)
    planes[:,:,9:11]=170
    centres = [(3,3),(3,12),(3,21),(13,3),(13,12),(13,21),(22,3),(22,12),(22,21)]
    vertices=[]
    for i,(x,y) in enumerate(centres):
        local=np.array([[x+.25,y+.25,9.5],[x+4.5,y+.25,9.625],[x+.25,y+5.,9.375]])
        if i==5: local[2]=local[1]
        vertices.append(local)
    planes[5,14,11]=0
    planes[4:7,22:26,9:11]=30
    planes[13:20,3:10,7:9]=145
    planes[15:18,13:18,11],planes[15:18,13:18,12]=80,110
    planes[23,24,8]=0
    perm=[d for d in range(3) if d!=axis]+[axis]
    points=np.asarray(vertices)[...,np.argsort(perm)]
    volume=planes.transpose(tuple(np.argsort([2-d for d in perm])))
    origin=np.array([100.,200.,300.])
    triangles=points+origin
    owners=np.array([0,1,2,3,4,5,6,6,7])
    minus,plus=np.full(8,-3.),np.full(8,3.)
    limits=np.array([[0.,0.,0.],[29.,36.,18.]])[:,np.argsort(perm)] + origin
    envelope=(np.full(8,-.25),np.full(8,.25)) if expanded else None
    want=_dense_fan(triangles,owners,axis,minus,plus,volume,origin,limits,70.25,80,envelope)
    basic=(triangles,owners,axis,minus,plus,8,volume,origin,limits,70.25,80)
    got=mesh._certify_band_fan(*basic, **({"envelope":envelope} if expanded else {}))
    np.testing.assert_array_equal(got,want)
    assert want[0] and not want[1] and not want[2] and not want[3] and not want[5]


def test_witness_profiles_equal_direct_rays_for_each_axis_and_duplicate():
    z,y,x=np.indices((21,23,24))
    volume=np.where((x%7<2)|(y%7<2)|(z%7<2),165,25).astype(np.uint8)
    volume[9:11,9,10]=0
    q=np.array([[7.1,11.4,11.25],[11.5,7.3,11.1],[11.25,11.15,7.5],[7.4,11.4,11.5],[9.5,9.,10.1]])
    witness=np.array([[0,3,3,4],[0,4,0,3],[1,1,4,1],[2,4,2,2]])
    axes=np.array([0,0,1,2]); org=np.zeros(3)
    tables,index=mesh._fixed_witness_profiles(q,witness,axes,6,volume,org,None,70.25,80)
    for axis in range(3):
        rows = axes==axis
        reference=mesh._anchor_band_table(q[witness[rows].ravel()],axis,6,volume,org,None,70.25,80)
        obtained=tables[axis][index[rows]].reshape(-1,6)
        assert np.isfinite(reference).any()
        np.testing.assert_array_equal(obtained.view(np.uint64),reference.view(np.uint64))
