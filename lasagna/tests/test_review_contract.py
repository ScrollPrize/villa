"""Adversarial public-contract regressions from villa-review 22 November.

These are software-contract tests, not scientific validation or a new IND set.
"""
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from vc_reader import images,tifxyz
from vc_reader import reader
from lasagna import offset_ct_snap as ocs
from lasagna import snap_offset_surface as cli
from test_offset_ct_snap import world,args,grid,block,gap_fit,touching_block,ORG,WINDINGS_Z,TOUCH_Z


SECRETS=('DUMMY_QUERY_TOKEN_19a8','DUMMY_PASSWORD_72f0','DUMMY_FRAGMENT_31ab','DUMMY_PRIVATE_PATH_109c')
REMOTE='https://user:'+SECRETS[1]+'@ct.example.invalid/'+SECRETS[3]+'?token='+SECRETS[0]+'#'+SECRETS[2]


def test_authenticated_locator_absent_from_stdout_and_published_metadata(world,monkeypatch,capsys):
    original=reader.open_zarr
    monkeypatch.setattr(reader,'open_zarr',lambda location:original(world['ct'])if location==REMOTE else original(location))
    assert cli.main(args(world,ct=REMOTE))==0
    out=world['tmp']/'out.tifxyz'
    shareable=capsys.readouterr().out+(out/'snap_report.json').read_text()+(out/'meta.json').read_text()
    assert all(secret not in shareable for secret in SECRETS)
    assert 'ct.example.invalid'in shareable


@pytest.mark.parametrize('phase',['open','shape','read'])
def test_remote_exception_body_is_never_reported(world,monkeypatch,capsys,phase):
    error='HTTP403 response reflects '+SECRETS[0]+' '+REMOTE
    class Failing:
        chunks=(128,128,128);dtype=np.dtype('uint8')
        @property
        def shape(self):
            if phase=='shape':raise RuntimeError(error)
            return(384,256,256)
        def __getitem__(self,index):raise RuntimeError(error)
    def opened(location):
        if phase=='open':raise RuntimeError(error)
        return Failing()
    monkeypatch.setattr(reader,'open_zarr',opened)
    assert cli.main(args(world,ct=REMOTE))==3
    logs=capsys.readouterr();assert all(secret not in logs.out+logs.err for secret in SECRETS)
    assert not(world['tmp']/'out.tifxyz').exists()


@pytest.mark.parametrize('which',['start','fit'])
def test_explicit_tifxyz_holes_are_not_delivered(world,which):
    mask=np.ones((6,6),np.uint8)*255;mask[2:4,2:4]=0
    images.write_tiff(str(world[which]/'mask.tif'),mask,compression=None)
    assert np.asarray(tifxyz.read(world[which],mask=True).valid).sum()==32
    assert cli.main(args(world))==3
    assert not(world['tmp']/'out.tifxyz').exists()


@pytest.mark.parametrize('roi',[[80,80,70,140,140,270],[80.25,80.125,70.5,140.75,140.875,270.5]])
def test_requested_roi_not_padded_block_controls_saved_vertices(world,roi):
    argv=args(world);k=argv.index('--roi');argv=argv[:k]+['--roi',*map(str,roi)]
    assert cli.main(argv)==0
    surface=tifxyz.read(world['tmp']/'out.tifxyz',mask=True);points=np.asarray(surface.xyz)[surface.valid]
    assert len(points)>0
    assert(points>=np.asarray(roi[:3])).all()and(points<np.asarray(roi[3:])).all()


@pytest.mark.parametrize('fallback',[False,True])
def test_final_postprocessing_loss_cannot_keep_an_accepted_delivery(monkeypatch,fallback):
    original=ocs.recover
    def lose_points(snap,*a,**k):
        q,state,d,n=original(snap,*a,**k);state=state.copy();keep=int(.54*snap.inside.sum());state.ravel()[keep:]=0
        return q,state,d,n
    monkeypatch.setattr(ocs,'recover',lose_points)
    result=ocs.snap_offset_surface(grid(150),gap_fit(),block(),ORG,1,allow_march_fallback=fallback)
    assert not result['accepted']
    assert not(result['state']>0).any()
    assert 'coverage'in result['refusal_reason'].lower()or'too few'in result['refusal_reason'].lower()


@pytest.mark.parametrize('fallback',[False,True])
def test_390_of_715_after_stayed_filter_is_below_final_gate(monkeypatch,fallback):
    x,y=np.meshgrid(40+np.arange(3)*24.,40+np.arange(10)*24.,indexing='ij')
    start=np.stack([x,y,np.full(x.shape,150.)],-1);fit=start.copy();fit[...,2]=190
    vol=np.full((380,320,320),30,np.uint8)
    for z in (150,190,230):vol[z-4:z+4]=160
    original=ocs.recover
    def with_stayed_tail(*a,**k):
        q,state,d,n=original(*a,**k);q=q.copy();state=state.copy()
        assert state.size==715
        q.reshape(-1,3)[390:,2]=150;state[:]=1
        return q,state,d,n
    monkeypatch.setattr(ocs,'recover',with_stayed_tail)
    result=ocs.snap_offset_surface(start,fit,vol,ORG,1,allow_march_fallback=fallback)
    assert result['domain'].sum()==715
    assert not result['accepted'] and not (result['state']>0).any()
    assert result['evidence']['final_candidate_vertices']==390
    assert result['evidence']['final_candidate_fraction']==pytest.approx(390/715)
    assert 'final coverage too low'in result['refusal_reason']


def test_exact_fifty_fifty_vote_is_reported_as_ambiguous(monkeypatch):
    x,y=np.meshgrid(np.linspace(40,140,6),np.linspace(40,140,6),indexing='ij')
    start=np.stack([x,y,np.full(x.shape,150.)],-1);fit=start.copy();fit[...,2]=190
    def tied(a,b,*unused):
        assert len(a)%2==0
        v=np.ones(len(a),int);v[:len(v)//2]=0;return v
    monkeypatch.setattr(ocs,'count_air',tied)
    result=ocs.snap_offset_surface(start,fit,block(),ORG,1)
    assert not result['accepted'];reason=result['refusal_reason'].lower()
    assert 'tie'in reason or'insufficient lead'in reason
    assert result['evidence']['one_gap_share']==result['evidence']['no_gap_share']==.5


def test_cli_uses_the_saved_refusal_reason(world,monkeypatch,capsys):
    result=cli.ocs.snap_offset_surface(grid(150),grid(152),block(),ORG,1)
    result['refusal_reason']='near tie: frozen reason, insufficient lead'
    monkeypatch.setattr(cli.ocs,'snap_offset_surface',lambda*a,**k:result)
    assert cli.main(args(world))==2
    logs=capsys.readouterr();report=json.loads((world['tmp']/'out.tifxyz'/'snap_report.json').read_text())
    assert report['refusal_reason']in logs.err


@pytest.mark.parametrize('one_share', [.518, .482])
def test_real_cli_near_tie_reports_vote_evidence_without_preset_diagnosis(world,monkeypatch,capsys,one_share):
    def split_votes(a,b,*unused):
        votes=np.zeros(len(a),int);votes[:round(len(a)*one_share)]=1;return votes
    monkeypatch.setattr(cli.ocs,'count_air',split_votes)
    assert cli.main(args(world))==2
    logs=capsys.readouterr();report=json.loads((world['tmp']/'out.tifxyz'/'snap_report.json').read_text())
    assert 'near tie'in report['refusal_reason']and report['refusal_reason']in logs.err
    assert 'offset.json'not in logs.err and '#2418'not in logs.err
    assert sum(report['evidence']['gap_vote_counts'])==report['valid_rays']


def test_gap_samples_remain_distinct_from_nonforward_and_reclassified_votes(monkeypatch):
    project = ocs.project_on_rays
    consensus = ocs.consensus_target

    def mixed_projection(*args):
        heights, xyz = project(*args)
        valid = np.isfinite(heights)
        heights[valid] = np.where(np.arange(valid.sum()) % 2 == 0, -1., 120.)
        return heights, xyz

    def known_target(*args):
        boundary, heights, raw = consensus(*args)
        return boundary, np.full_like(heights, 40.), raw

    monkeypatch.setattr(ocs, 'project_on_rays', mixed_projection)
    monkeypatch.setattr(ocs, 'consensus_target', known_target)
    monkeypatch.setattr(ocs, 'count_air', lambda start, *args: np.ones(len(start), int))
    result = ocs.snap_offset_surface(grid(150), grid(190), block(), ORG, 1)
    ev = result['evidence']
    sampled, nonforward = ev['forward_gap_samples'], ev['nonforward_unsampled']
    assert sampled > 0 and nonforward > 0
    assert ev['sampled_gap_counts'] == [0, sampled, 0]
    assert ev['one_gap_reclassified_as_two'] == sampled
    assert ev['gap_vote_counts'] == [nonforward, 0, sampled]
    assert nonforward + sampled == ev['gap_votes_cast'] == result['valid_rays']


def test_sparse_initial_fit_preserves_the_passing_gap_vote(monkeypatch):
    snap = ocs.snap_to_paper

    def sparse_fit(points, *args, **kwargs):
        result = snap(points, *args, **kwargs)
        if np.median(points[..., 2]) > 175:
            result.state[::2] = 0
        return result

    monkeypatch.setattr(ocs, 'snap_to_paper', sparse_fit)
    result = ocs.snap_offset_surface(grid(150), grid(190), block(), ORG, 1)
    ev = result['evidence']
    assert result['verdict'] == 2 and not result['accepted'] and result['delivery_basis'] is None
    assert ev['one_gap_share'] == 1 and 'passed the vote' in ev['gap_vote_reason']
    assert result['refusal_reason'] == ev['initial_coverage_reason']
    assert f"{ev['initial_placed_vertices']}/{ev['initial_eligible_vertices']}" in result['refusal_reason']
    assert 'coverage' in result['refusal_reason'] and 'double' not in result['refusal_reason']


@pytest.mark.parametrize(('fit', 'exit_code', 'basis'), [('fit', 4, 'ct_march'), ('stay', 2, None)])
def test_fallback_preserves_original_near_tie_in_all_outputs(world, monkeypatch, capsys, fit, exit_code, basis):
    project = cli.ocs.project_on_rays

    def forward_projection(*args):
        heights, xyz = project(*args)
        heights[np.isfinite(heights)] = 40.
        return heights, xyz

    def near_tie(starts, *args):
        votes = np.zeros(len(starts), int)
        votes[:round(.518 * len(starts))] = 1
        return votes

    monkeypatch.setattr(cli.ocs, 'project_on_rays', forward_projection)
    monkeypatch.setattr(cli.ocs, 'count_air', near_tie)
    assert cli.main(args(world, fit=fit) + ['--fallback-march']) == exit_code
    logs = capsys.readouterr()
    out = world['tmp'] / 'out.tifxyz'
    report = json.loads((out / 'snap_report.json').read_text())
    stdout = json.loads(logs.out)
    assert stdout == json.loads((out / 'meta.json').read_text())['offset_ct_snap']
    assert stdout == {key: value for key, value in report.items() if key != 'params'}
    assert report['winding_verified'] is False and report['accepted'] is False
    assert report['delivery_basis'] == basis
    ev = report['evidence']
    assert 'near tie' in ev['gap_vote_reason'] and ev['gap_vote_reason'] in logs.err
    assert report['fallback_marched'] == (exit_code == 4)
    if basis == 'ct_march':
        assert report['refusal_reason'] is None and report['marched'] == report['delivered'] > 0
        assert ev['fit_sheet_refusal_reason'] in logs.err
        assert 'winding identity remains unverified' in logs.err and 'first sheet beyond the air' not in logs.err
    else:
        assert report['refusal_reason'] == report['fallback_refused']
        assert logs.err.count(report['refusal_reason']) == 1
        assert 'min_forward_vox' in report['refusal_reason'] and report['delivered'] == 0


@pytest.mark.parametrize("old_binding", [False, True], ids=["vc-absent", "sampler-absent"])
def test_only_winding_field_requires_the_native_sampler(world, monkeypatch, capsys, old_binding):
    if old_binding:
        vc = ModuleType("vc")
        vc.volume = ModuleType("vc.volume")
        monkeypatch.setitem(sys.modules, "vc", vc)
        monkeypatch.setitem(sys.modules, "vc.volume", vc.volume)
    else:
        monkeypatch.setitem(sys.modules, "vc", None)
        monkeypatch.setitem(sys.modules, "vc.volume", None)

    assert cli.main(args(world)) == 0
    report = json.loads((world["tmp"] / "out.tifxyz" / "snap_report.json").read_text())
    assert report["delivered"] == 961
    monkeypatch.setattr(cli, "ct_crop", lambda *a, **kw: pytest.fail("read CT without NormalSampler"))
    assert cli.main(args(world, out="field.tifxyz") + ["--winding-field", "unused.zarr"]) == 3
    assert "--winding-field requires vc.volume.NormalSampler" in capsys.readouterr().err
    assert not (world["tmp"] / "field.tifxyz").exists()
    points = np.zeros((1, 3))
    with pytest.raises(ValueError, match=r"--winding-field requires vc\.volume\.NormalSampler"):
        ocs.oriented_winding_flow.OrientedField("unused.zarr", points, points)


@pytest.mark.parametrize(("proposed", "outside", "status", "delivered"), [
    (36, 0, 4, 36),
    (36, 18, 2, 0),
    (0, 0, 2, 0),
])
def test_field_retry_reports_the_saved_delivery(tmp_path, monkeypatch, capsys,
                                                proposed, outside, status, delivered):
    """Script just the two localization stages. Exercise the real final gate and CLI output."""
    from test_offset_ct_snap import write_grid, ZarrWriter

    axis = 2. + 4. * np.arange(6)
    y, x = np.meshgrid(axis, axis, indexing="ij")
    start = np.stack((x, y, np.full_like(x, 4.)), axis=-1)
    fit = start.copy()
    fit[..., 2] = 14.
    vol = np.full((32, 32, 32), 10, np.uint8)
    vol[14] = 200
    ct = tmp_path / "ct.zarr"
    ZarrWriter.create(ct, shape=vol.shape, chunks=vol.shape, dtype="uint8")[:] = vol
    initial_reason = "march placed too few vertices: 0/36 vertices in the march domain, minimum 55.0%"

    def refused(start_xyz, fit_xyz, vol, org, sign, *, params, **kwargs):
        state = np.zeros((6, 6), np.int8)
        params["_input_domain"] = np.ones_like(state, dtype=bool)
        return dict(accepted=False, verdict=2, xyz=start_xyz, state=state,
                    evidence={}, grid_step=4., grid_subdivision=1, median_fit_normal_move_vox=10.,
                    paper_threshold=50., fallback_marched=False,
                    fallback_refused=initial_reason, refusal_reason=initial_reason)

    def propose(start, fit, start_normal, fit_normal, previous, state, *args, **kwargs):
        assert not state.any()
        xyz, new_state = fit.copy(), state.copy()
        new_state.flat[:proposed] = 4
        if outside:
            xyz.reshape(-1, 3)[:outside, 0] = -10.
        return xyz, new_state, {}

    monkeypatch.setattr(cli.ocs, "_snap_offset_surface_impl", refused)
    monkeypatch.setattr(cli.ocs.oriented_winding_flow, "require_normal_sampler", lambda: object)
    monkeypatch.setattr(cli.ocs.oriented_winding_flow, "place", propose)
    output = tmp_path / "out.tifxyz"
    cmd = ["--start", str(write_grid(tmp_path / "start.tifxyz", start)),
           "--fit", str(write_grid(tmp_path / "fit.tifxyz", fit)), "--ct", str(ct),
           "--offset", "1", "--out", str(output), "--roi", "0", "0", "0", "32", "32", "32",
           "--fallback-march", "--winding-field", str(tmp_path / "field.json")]
    assert cli.main(cmd) == status
    logs = capsys.readouterr()
    report = json.loads((output / "snap_report.json").read_text())
    assert json.loads(logs.out) == json.loads((output / "meta.json").read_text())["offset_ct_snap"]
    assert json.loads(logs.out) == {k: v for k, v in report.items() if k != "params"}
    surface = tifxyz.read(output, mask=True)
    saved_state = np.asarray(images.read(str(output / "snap_state.tif")))
    assert np.array_equal(np.asarray(surface.valid), saved_state > 0)
    assert report["delivered"] == np.count_nonzero(saved_state) == delivered
    assert report["not_delivered"] == 36 - delivered and report["vertices_in_domain"] == 36
    assert report["accepted"] is False and report["winding_verified"] is False
    evidence = report["evidence"]
    assert evidence["final_candidate_vertices"] == proposed - outside
    assert evidence["pre_field_refusal_reason"] == initial_reason
    if delivered:
        assert report["fallback_marched"] and report["delivery_basis"] == "ct_field_roundtrip"
        assert report["refusal_reason"] is None and report.get("fallback_refused") is None
        assert np.array_equal(np.asarray(surface.xyz)[surface.valid], fit.reshape(-1, 3))
        assert "36 provisional vertices" in logs.err
    else:
        assert not report["fallback_marched"] and report["delivery_basis"] is None
        assert report["refusal_reason"] == report["fallback_refused"]
        if outside:
            assert "18/36 eligible vertices" in report["refusal_reason"]
        else:
            assert report["refusal_reason"] == initial_reason
    assert logs.err.count(initial_reason) == 1
    if delivered or outside:
        assert "before winding-field recovery: " + initial_reason in logs.err


def test_help_describes_fallback_and_repair_without_claiming_winding_identity(capsys):
    with pytest.raises(SystemExit) as stop:
        cli.main(['--help'])
    assert stop.value.code == 0
    help_text = ' '.join(capsys.readouterr().out.split())
    assert 'fit_sheet' in help_text and 'ct_march' in help_text
    assert 'winding identity remains unverified' in help_text and 'height and mesh continuity checks' in help_text
    assert 'deliver the sheet the fit sits on' not in help_text and 'start-winding pocket' not in help_text


@pytest.mark.parametrize(('case', 'expected'), [
    ('vote', 'two-or-more class'),
    ('coverage', 'eligible vertices'),
    ('height', 'median snapped height'),
    ('filtered', 'local height filter retains'),
])
def test_fitted_ridge_fallback_reports_the_observed_rejection(monkeypatch, case, expected):
    if case == 'vote':
        monkeypatch.setattr(ocs, 'count_air', lambda starts, *args: np.full(len(starts), 2, int))
    else:
        recover = ocs.recover

        def restricted_candidate(*args):
            xyz, state, shift, recovered = recover(*args)
            xyz, state = xyz.copy(), state.copy()
            if case == 'coverage':
                state[1:] = 0
            elif case == 'height':
                xyz[..., 2] = WINDINGS_Z[0] + 4
            else:
                xyz[..., 2].flat[:int(.48 * state.size)] = WINDINGS_Z[0]
            return xyz, state, shift, recovered

        monkeypatch.setattr(ocs, 'recover', restricted_candidate)
    result = ocs.snap_offset_surface(grid(WINDINGS_Z[0]), grid(TOUCH_Z), touching_block(), ORG, 1,
                                     allow_march_fallback=True)
    reason = result['evidence']['fit_sheet_refusal_reason']
    assert expected in reason and 'winding' not in reason
    assert reason in result['refusal_reason']
    if case == 'vote':
        n = result['valid_rays']
        assert f'{n}/{n} valid projected rays' in reason


def smooth_fixture(step=4.):
    x,y=np.meshgrid(np.arange(7)*step+6,np.arange(7)*step+6,indexing='ij');p=np.stack([x,y,np.full(x.shape,20.)],-1);normal=np.zeros_like(p);normal[...,2]=1
    snap=SimpleNamespace(points=p,normals=normal,ridges=[[np.array([8.])for _ in range(7)]for _ in range(7)])
    return snap,p,np.ones((7,7),np.int8),np.ones((7,7),bool),np.full((64,80,80),255,np.uint8)


def test_preferred_ridge_cannot_override_four_voxel_displacement_limit():
    snap,p,state,domain,volume=smooth_fixture();q=p.copy();q[...,2]+=8;q[3,3,2]=20
    out=ocs.regularize_within_paper(snap,q,state,domain,volume,np.zeros(3),100,params=dict(ocs.PARAMS,smooth_iters=1))
    assert np.linalg.norm(out-q,axis=-1).max()<=4.+1e-6
    assert out[3,3,2]>q[3,3,2]  # the bounded correction ran, not a vacuous full rollback


def test_smoothing_keeps_tangential_part_of_a_marched_input():
    snap,p,state,domain,volume=smooth_fixture();q=p.copy();q[...,2]+=8;q[3,3,0]+=10
    out=ocs.regularize_within_paper(snap,q,state,domain,volume,np.zeros(3),100,params=dict(ocs.PARAMS,smooth_iters=1))
    delta=out-q;assert np.linalg.norm(delta,axis=-1).max()<=4.+1e-6
    assert np.allclose(delta[...,:2],0)


def test_four_voxel_limit_also_holds_after_float32_export_at_scan_coordinates():
    snap,p,state,domain,volume=smooth_fixture();org=np.full(3,12500.)
    snap.points=p+org;snap.normals[:]=1/np.sqrt(3)
    q=snap.points+8*snap.normals;q[3,3]=snap.points[3,3]
    out=ocs.regularize_within_paper(snap,q,state,domain,volume,org,100,params=dict(ocs.PARAMS,smooth_iters=1))
    serialized_before=q.astype(np.float32).astype(float);serialized_after=out.astype(np.float32).astype(float)
    assert np.linalg.norm(serialized_after-serialized_before,axis=-1).max()<=4+1e-6


def test_smoothing_cannot_cross_dark_material_between_midpoint_and_endpoint():
    snap,p,state,domain,volume=smooth_fixture(step=8.);snap.ridges=[[np.array([4.])for _ in range(7)]for _ in range(7)];q=p.copy();q[...,2]+=4;q[3,3,2]=20;volume[23]=0
    out=ocs.regularize_within_paper(snap,q,state,domain,volume,np.zeros(3),100,params=dict(ocs.PARAMS,smooth_iters=1))
    assert np.array_equal(out[3,3],q[3,3])


def test_pocket_repair_cannot_trade_or_add_long_edges():
    x,y=np.meshgrid(np.arange(9)*4.,np.arange(9)*4.,indexing='ij');before=np.stack([x,y,np.full(x.shape,50.)],-1);before[3:6,3:6,2]=14;after=before.copy();after[4,4,2]=47
    state=np.ones((9,9),np.int8);changed=state.copy();changed[4,4]=3;level=np.full((9,9),50.)
    q,st,kept,rolled=ocs.commit_repairs(before,state,before[...,2],after,changed,after[...,2],level)
    assert kept==0 and rolled==1
    assert np.array_equal(q,before)and np.array_equal(st,state)


@pytest.mark.parametrize('part',['snap_report.json','meta.json'])
def test_failed_json_write_leaves_no_readable_destination_and_retry_succeeds(world,monkeypatch,part):
    original=Path.open
    def fail(self,mode='r',*a,**k):
        if self.name==part and any(c in mode for c in 'wax'):raise OSError('injected output failure')
        return original(self,mode,*a,**k)
    with monkeypatch.context()as m:
        m.setattr(Path,'open',fail)
        try:code=cli.main(args(world))
        except OSError:code=3
        assert code==3
    out=world['tmp']/'out.tifxyz';assert not out.exists()
    assert cli.main(args(world))==0
    assert(out/'snap_report.json').is_file()and(out/'meta.json').is_file()


def test_final_directory_is_not_visible_while_arrays_are_being_written(world,monkeypatch):
    original=images.write_tiff;out=world['tmp']/'out.tifxyz';observed=[]
    def inspect(path,*a,**k):
        observed.append(out.exists());return original(path,*a,**k)
    monkeypatch.setattr(images,'write_tiff',inspect)
    assert cli.main(args(world))==0
    assert observed and not any(observed)
