"""Constructive and adverse trials for atomic region registration on a native CT."""
import unittest

import numpy as np

from lasagna import mesh_integrity as mesh
from lasagna import regional_placement as region


class ConstantDensity:
    spacing = 6.0

    def __init__(self, period=18.0):
        self.period = period

    def sample(self, pts):
        return np.full(pts.shape[:-1], 1.0 / self.period)

    def integral(self, start, end):
        return np.linalg.norm(end - start, axis=-1) / self.period


def fixture():
    iy, ix = np.indices((7, 9))
    fit = np.stack((6.0 + 3 * ix, 6.0 + 3 * iy, np.full(ix.shape, 20.0)), axis=-1)
    normal = np.zeros_like(fit)
    normal[...,2] = 1.
    start = fit.copy()
    start[...,2] = 2.
    old = fit.copy()
    old[...,2] = np.where(ix < 4, 12., 19.)
    vol = np.full((34,38,42), 25, np.uint8)
    vol[10:14] = 170
    vol[18:23] = 200
    return dict(fit=fit, axis=normal, start=start, old=old, vol=vol,
                live=np.ones(ix.shape,bool), origin=np.zeros(3))


def observe(data, *, reverse_delta=0., period=18., guide_offset=0.):
    fit, axis, old = (data[k] for k in ("fit","axis","old"))
    origin, live, vol, start = (data[k] for k in ("origin","live","vol","start"))
    offsets = np.arange(-15,14,dtype=np.float32)
    positions = (fit[:,:,None]+offsets[None,None,:,None]*axis[:,:,None]-origin).astype(np.intp)
    x,y,z = positions.transpose(3,0,1,2)
    profile = vol[z,y,x]
    old_return = start.copy()
    old_return[...,2] += fit[...,2]-old[...,2]
    return region.observe(fit,axis,old,live,profile,offsets,np.zeros(live.shape,np.float32),
                          75.,ConstantDensity(period),start,start+[reverse_delta,0.,0.],
                          live.copy(),old_return,live.copy(),expected=np.full(live.shape,guide_offset))


def register(data, obs, roi=None):
    old, live = data["old"],data["live"]
    q = old.astype(np.float32).astype(float).reshape(-1,3)
    states = live.copy()
    fit = np.asarray(data["fit"],np.float32).astype(float)
    stats = region.register(q,states.ravel(),states.shape,data["start"].reshape(-1,3),
        fit.reshape(-1,3),data["vol"],data["origin"],75.,80.,roi,obs)
    np.testing.assert_array_equal(states, live)
    return q.reshape(old.shape), stats


def diagonal_valley_case():
    d = fixture()
    obs = observe(d)
    row, column = 2, 2
    y = int(d["fit"][row,column,1])
    x = int(d["fit"][row,column,0])
    # On the diagonal of one X,Z cell the native linear samples are
    # 88.75 at both endpoints, but the bilinear mid-point drops to 67.5.
    d["vol"][20,y,x],d["vol"][20,y,x+1] = 110,25
    d["vol"][21,y,x],d["vol"][21,y,x+1] = 25,110
    obs["fit"] = d["fit"].copy()
    obs["axis"] = obs["axis"].copy()
    step = np.array([1.,0.,1.])/np.sqrt(2.)
    frac = (1.-1./np.sqrt(2.))/2.
    peak = np.array([x+frac,y,20.+frac]).astype(np.float32).astype(float)
    end = (peak+step).astype(np.float32).astype(float)
    obs["fit"][row,column] = peak
    obs["axis"][row,column] = step
    obs["target"][:] = 2.
    obs["target"][row,column] = 0.
    obs["hi"][row,column] = 1.
    return d, obs, peak, end


class RegionRegistrationTests(unittest.TestCase):
    def test_coherent_block_crosses_air_and_softens_one_crown_without_any_cut(self):
        d = fixture()
        obs = observe(d)
        self.assertIsNotNone(obs)
        q, s = register(d,obs)
        self.assertEqual(s["accepted_components"],1)
        self.assertEqual(s["accepted_core"],28)
        self.assertEqual(s["accepted_crown"],7)
        np.testing.assert_array_equal(q[:,:4,2],20.)
        np.testing.assert_allclose(q[:,4,2],19.5)
        np.testing.assert_array_equal(q[:,5:],d["old"][:,5:])
        self.assertEqual(s["newly_withheld"],0)
        np.testing.assert_array_equal(q,q.astype(np.float32).astype(float))
        live = d["live"].ravel()
        g = mesh._Mesh(d["live"],d["start"].reshape(-1,3),d["fit"].reshape(-1,3),q.reshape(-1,3),live,False)
        self.assertEqual(g.counts(q.reshape(-1,3),live),(0,0))
        self.assertTrue(mesh._material_valid(q.reshape(-1,3),d["vol"],d["origin"],75.,80.,None).all())

    def test_forward_reverse_must_reach_the_same_start_anchor(self):
        d = fixture()
        # Returning to a different anchor 9 voxels away still lands on the flat start sheet.
        self.assertIsNone(observe(d,reverse_delta=9.))
        q,s = register(d,None)
        np.testing.assert_array_equal(q,d["old"])
        self.assertEqual(s["accepted_components"],0)

    def test_two_turns_or_contact_without_separating_air_do_not_generate_a_region(self):
        d = fixture()
        self.assertIsNone(observe(d,period=9.))
        d["vol"][10:23] = 180
        self.assertIsNone(observe(d))

    def test_two_distinct_candidate_bands_in_the_forward_uncertainty_are_rejected(self):
        d=fixture()
        d["vol"][22:24]=25
        d["vol"][24]=180
        self.assertIsNone(observe(d,guide_offset=2.))

    def test_export_guard_commits_the_same_atomic_patch_through_its_public_entry(self):
        d = fixture()
        ob = observe(d)
        states = np.ones(d["live"].shape, np.int8)
        out, st, ev = mesh.guard_export_geometry(
            d["old"], states, d["start"], d["fit"], d["vol"], d["origin"], 75., 80.,
            fallback_xyz=d["old"], fallback_state=states, preserve_existing=True,
            absolute_overlay=True, region={"observation": ob})
        reference, report = register(d,ob)
        np.testing.assert_array_equal(out, reference)
        np.testing.assert_array_equal(st, states)
        self.assertEqual(ev["regional_registration"],report)
        self.assertEqual(ev["final_delivered"],int(states.sum()))
        self.assertEqual((ev["edge_violations_after"],ev["face_violations_after"],ev["dark_after"]),(0,0,0))

    def test_transport_exposes_the_evidence_from_matching_forward_and_reverse_seeds(self):
        from unittest.mock import patch
        from lasagna import oriented_winding_flow as flow
        d=fixture()
        d["vol"][1:4]=200
        class StraightField:
            def __init__(self,*args):
                self.density=ConstantDensity()
            def advance(self,positions,initial):
                return positions+18.*initial,initial,np.ones(len(positions),bool)

        def earlier(start,fit,sn,fn,old,state,*args,**kwargs):
            return old,state.copy(),{}

        sink={}
        states=np.ones(d["live"].shape,np.int8)
        with patch.object(flow,"OrientedField",StraightField), patch.object(flow.first,"place",earlier):
            positions,state,ev=flow.place(d["start"],d["fit"],d["axis"],d["axis"],d["old"],states,
                d["live"],d["vol"],d["origin"],75.,winding_field=object(),region_sink=sink)
        self.assertIsNotNone(sink.get("observation"))
        recorded=ev["oriented_field_roundtrip"]["region_observations"]
        self.assertEqual(recorded["witness"],28)
        self.assertGreater(recorded["same_start_roundtrip"],recorded["witness"])
        np.testing.assert_array_equal(sink["observation"]["witness"],observe(d)["witness"])

    def test_dark_pore_between_three_bright_edges_rejects_the_entire_block(self):
        d = fixture()
        ob = observe(d)
        d["vol"][20,7,7] = 20
        tri = d["fit"][[0,1,0],[0,0,1]]
        min_on_edges = mesh.segment_min_ct(tri,np.roll(tri,1,axis=0),d["vol"],d["origin"])
        self.assertTrue((min_on_edges > 80.5).all())
        q,s = register(d,ob)
        np.testing.assert_array_equal(q,d["old"])
        self.assertEqual(s["refused"],{"air_or_unproved_face":1})

    def test_subvoxel_oblique_valley_between_a_bright_peak_and_export_is_rejected(self):
        d, obs, peak, end = diagonal_valley_case()
        self.assertTrue(mesh._material_valid(np.stack((peak,end)),d["vol"],d["origin"],75.,80.,None).all())
        self.assertAlmostEqual(float(mesh.segment_min_ct(peak[None],end[None],d["vol"],d["origin"])[0]),67.5,places=4)
        self.assertFalse(region._same_band_as_witness(peak[None],end[None],d["vol"],d["origin"],75.,80.,None))
        actual, evidence = register(d,obs)
        np.testing.assert_array_equal(actual,d["old"])
        self.assertEqual(evidence["refused"],{"peak_disconnected":1})

    def test_exported_native_threshold_and_roi_are_atomic(self):
        for bad in ("quantized","roi","missing"):
            with self.subTest(bad=bad):
                d = fixture(); ob = observe(d); roi=None
                if bad == "quantized":
                    d["vol"][20,6,6] = 80
                elif bad == "missing":
                    d["vol"][14:18] = 0
                else:
                    roi=(np.array([0.,0.,0.]),np.array([38.,38.,20.]))
                q,s=register(d,ob,roi)
                np.testing.assert_array_equal(q,d["old"])
                self.assertEqual(s["accepted_components"],0)

    def test_single_scan_witness_is_too_small_and_never_opens_holes(self):
        d=fixture()
        d["live"][3,7]=False
        ob=observe(d)
        ob["witness"][:]=False
        ob["witness"][0,:2]=True
        q,s=register(d,ob)
        np.testing.assert_array_equal(q,d["old"])
        self.assertEqual(s["accepted_components"],0)

    def test_one_invalid_seam_blocks_every_inside_edit(self):
        d=fixture()
        ob=observe(d)
        # Keep the existing exterior fixed while asserting an opposed reference
        # orientation on one touched face only; the CT under that face is bright.
        d["start"][0,0,[0,1]] += 4.
        q,s=register(d,ob)
        np.testing.assert_array_equal(q,d["old"])
        self.assertEqual(s["refused"],{"geometry":1})

    def test_failed_crown_cannot_jump_an_air_seam(self):
        d=fixture(); ob=observe(d)
        # A previously asserted same-band rim acquires a distinct dark slit.
        d["old"][:,4,2]=12.
        q,s=register(d,ob)
        np.testing.assert_array_equal(q,d["old"])
        self.assertEqual(s["accepted_components"],0)
        self.assertEqual(s["refused"],{"crown_leaves_native_band":1})


if __name__=="__main__":
    unittest.main()
