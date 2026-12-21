"""Native continuous observer and seed API contracts."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
from test_fiber_chunk_trace import inputs, handles, chunk_config, trace_config
from vc import fiber_trace as ft
pytest.importorskip("msgpack")
pytest.importorskip("vesuvius")
from vc.fiber_stream_volume import NativeCT, uniform_path, save_page, read_page

def test_cooperative_scheduler_cold_ct_and_resume(inputs):
    import json
    from test_fiber_trace import _write_u8_zarr
    field,normals=handles(inputs)
    trace=trace_config();trace.width_relative_tolerance=.3;trace.width_hard_relative_tolerance=.2
    ct=inputs/'ct'
    _write_u8_zarr(ct,np.full((32,32,256),17,dtype=np.uint8))
    options=dict(workers=4,active_fibers=40,seed_workers=2,max_open=4,
                 policy_grid_base=4,decision_base=64,maximum_base=256,
                 box_base_xyz=[[0,0,0],[256,32,32]],ct_locator=str(ct),ct_level=0)
    output=inputs/'stream'
    keys=[[i,0,0] for i in range(4)]
    result=json.loads(ft.run_stream_volume(field,normals,trace,chunk_config(),json.dumps(options),keys,str(output)))
    assert result['complete'] and result['finished_tiles']==4
    assert result['started_pairs']==result['finished_pairs']>0
    assert result['active_fibers']==0 and result['peak_active_fibers']<=40
    assert result['collision_checks']>0 and result['pieces']>0
    assert result['reverse_policy']['enabled']
    assert result['reverse_checks']>0
    pages=sorted((output/'tiles').glob('*.msgpack.zst'))
    for page in pages:
        payload=read_page(page)
        assert payload['version']==2 and payload['attribute_schema_version']==1
        for piece in payload['pieces']:
            assert 'width_history_base' not in piece and 'cumulative_cost' not in piece
            n=len(piece['points_base'])
            point=piece['point_attributes'];segment=piece['segment_attributes'];fiber=piece['fiber_attributes']
            for v in point.values():assert len(v['values'])==n
            for v in segment.values():assert len(v['values'])==n-1
            np.testing.assert_allclose(point['width']['values'],20)
            normal=np.array(point['fiber_normal']['values'])
            np.testing.assert_allclose(np.linalg.norm(normal,axis=1),1,atol=1e-6)
            length=np.array(segment['traced_length']['values'])
            quality=np.array(segment['modulated_presence']['values'])
            cost=np.array(segment['tracer_cost']['values'])
            assert np.isfinite(cost).all() and (cost>=-1e-9).all()
            assert ((quality>=-1e-6)&(quality<=1+1e-6)).all()
            np.testing.assert_allclose(fiber['width_mean']['values'],20)
            np.testing.assert_allclose(fiber['tracer_cost_sum']['values'],cost.sum())
            np.testing.assert_allclose(fiber['modulated_presence_mean']['values'],np.average(quality,weights=length))
    before={p.name:(p.stat().st_mtime_ns,p.read_bytes()) for p in pages}
    assert len(pages)==4
    resumed=json.loads(ft.run_stream_volume(field,normals,trace,chunk_config(),json.dumps(options),keys,str(output)))
    assert resumed['complete'] and resumed['started_pairs']==0
    assert resumed['pieces']==result['pieces']
    np.testing.assert_allclose(resumed['kept_base'],result['kept_base'],rtol=1e-12)
    assert before=={p.name:(p.stat().st_mtime_ns,p.read_bytes()) for p in pages}
    # A native exception must survive future.get(), not be masked by cleanup.
    import pytest
    with pytest.raises(ValueError,match='reverse policy differs'):
        ft.run_stream_volume(field,normals,trace,chunk_config(),
            json.dumps(dict(options,reverse_consistency=False)),keys,str(output))
    disabled=ft.stream_trace_config(ft.stream_trace_config(trace),False)
    off=json.loads(ft.run_stream_volume(field,normals,disabled,chunk_config(),
        json.dumps(dict(options,reverse_consistency=False)),keys,str(inputs/'stream-off')))
    assert off['complete'] and off['reverse_checks']==0
    assert not off['reverse_policy']['enabled']
    # Incompatible historical pages must never be treated as completed work.
    import msgpack
    from vc_reader.reader import compress_bytes
    original=pages[0].read_bytes()
    old=read_page(pages[0]);old['version']=1
    pages[0].write_bytes(compress_bytes(msgpack.packb(old,use_bin_type=True),dict(id='zstd',level=1)))
    with pytest.raises(ValueError,match='old outputs cannot be reused'):
        ft.run_stream_volume(field,normals,trace,chunk_config(),json.dumps(options),keys,str(output))
    pages[0].write_bytes(original)
    options['ct_level']=9
    with pytest.raises(ValueError,match='CT level unavailable'):
        ft.run_stream_volume(field,normals,trace,chunk_config(),json.dumps(options),keys,str(output))

def test_stream_defaults_enable_tuned_reverse_policy():
    original=trace_config()
    cfg=ft.stream_trace_config(original)
    assert original.to_dict()['replay_reverse_interval_base']==0
    values=cfg.to_dict()
    assert values['replay_reverse_interval_base']==512
    assert values['replay_reverse_delay_steps']==4
    assert values['replay_reverse_convergence_min_base']==1024
    assert values['replay_reverse_convergence_distance_base']==8
    assert values['replay_reverse_convergence_angle_degrees']==10
    assert values['replay_reverse_convergence_steps']==1
    assert values['replay_reverse_to_start'] and values['replay_reverse_all_endpoints']
    assert ft.stream_trace_config(cfg,False).to_dict()['replay_reverse_interval_base']==0
    assert ft.stream_trace_config(cfg,False).to_dict()['replay_reverse_delay_steps']==0
    assert ft.stream_trace_config(cfg,False).to_dict()['replay_reverse_convergence_min_base']==0
    values['replay_reverse_interval_base']=256
    cfg=ft.TraceConfig.from_dict(values)
    assert ft.stream_trace_config(cfg).to_dict()['replay_reverse_interval_base']==256

def test_legacy_reference_cannot_silently_skip_default_reverse_checks(tmp_path):
    import json
    import pytest
    from vc.fiber_stream_volume import main
    config=tmp_path/'config.json'
    config.write_text(json.dumps({'stream':{}}))
    with pytest.raises(ValueError,match='FW/BW verification requires the native runner'):
        main([str(config),str(tmp_path/'output'),'--python-reference'])

def test_native_coverage_matches_shared_policy():
    from vesuvius.neural_tracing.tracers.fibers.tracing.volume_policy import Owned,LivePaths,unit,tangents
    rng=np.random.default_rng(271)
    old=Owned(32,merge=50);native=ft.VolumeCoverage(32,50)
    for fid in range(20):
        points=np.cumsum(rng.normal(size=(30,3)),axis=0)+rng.uniform(-40,40,3)
        width=float(rng.uniform(40,100));old.add(points,fid,width);native.add_owned(points,fid,width)
        queries=points+rng.normal(scale=.3,size=points.shape);dirs=tangents(points)
        for gate in (0.,.2):
            expected=old.owner(queries,dirs,2,widths=width,tolerance=gate)
            actual=[native.owner(p,d,2,width,gate) for p,d in zip(queries,dirs)]
            np.testing.assert_array_equal(actual,expected)
    live=LivePaths(2);a=rng.normal(size=(8,3));ids=np.arange(8)
    for step in range(70):
        b=a+rng.normal(size=a.shape);dirs=unit(b-a);width=np.linspace(40,100,len(ids))
        expected=live.hits(b,dirs,ids,step,width,.2)
        actual=[native.live_hit(p,d,2,int(i),step,float(w),.2) for p,d,i,w in zip(b,dirs,ids,width)]
        np.testing.assert_array_equal(actual,expected)
        live.add(a,b,ids,step,width)
        for p,q,i,w in zip(a,b,ids,width):native.add_live(p,q,int(i),step,float(w))
        if step==20:
            live.drop([1,2]);native.drop_live(1);native.drop_live(2)
        a=b
        if step==20:
            keep=~np.isin(ids,[1,2]);a=a[keep];ids=ids[keep]

def test_bulk_owned_coverage_matches_incremental():
    rng=np.random.default_rng(314)
    paths=[np.cumsum(rng.normal(size=(int(rng.integers(1,60)),3))*3,axis=0)+rng.uniform(0,200,3) for _ in range(300)]
    widths=[float(w) for w in rng.uniform(40,100,len(paths))];ids=list(range(len(paths)))
    incremental=ft.VolumeCoverage(32,500)
    for p,i,w in zip(paths,ids,widths):incremental.add_owned(p,i,w)
    incremental.flush_owned()
    bulk=ft.VolumeCoverage(32,500)
    half=len(paths)//2  # two batches: the second appends to existing bins
    bulk.add_owned_bulk(paths[:half],ids[:half],widths[:half],threads=3)
    bulk.add_owned_bulk(paths[half:],ids[half:],widths[half:],threads=5)
    queries=np.concatenate(paths)+rng.normal(scale=2,size=(sum(map(len,paths)),3))
    dirs=rng.normal(size=queries.shape)
    for gate in (0.,.2):
        for p,d,w in zip(queries,dirs,rng.uniform(40,100,len(queries))):
            assert bulk.owner(p,d,6,float(w),gate)==incremental.owner(p,d,6,float(w),gate)


def test_stream_width_callbacks_and_concurrency(inputs):
    field,normals=handles(inputs)
    cfg=trace_config();cfg.width_relative_tolerance=.3;cfg.width_hard_relative_tolerance=.2
    cfg.sampling_window_voxels=64
    def one(_):
        seen=[]
        def observe(p,d,w,step):
            seen.append((p,d,w,step));return step<4
        result=ft.trace_stream(field,normals,[32,16,16],[1,0,0],160,cfg,2,observe,20)
        assert result['reason']=='observer_stop'
        assert [v[3] for v in seen]==[2,4]
        assert len(result['points'])==5
        np.testing.assert_allclose(result['widths'],20)
        np.testing.assert_allclose([v[2] for v in seen],20)
        return np.asarray(result['points'])
    with ThreadPoolExecutor(8) as pool:
        outputs=list(pool.map(one,range(16)))
    for result in outputs[1:]:np.testing.assert_array_equal(result,outputs[0])

def test_moving_sampling_window_matches_direct_sampling(inputs):
    # A 16-voxel window is reloaded in place several times along this trace.
    field,normals=handles(inputs)
    results=[]
    for window in (0,16,64):
        cfg=trace_config();cfg.width_relative_tolerance=.3;cfg.width_hard_relative_tolerance=.2
        cfg.sampling_window_voxels=window
        result=ft.trace_stream(field,normals,[20,16,16],[1,0,0],400,cfg,2,lambda p,d,w,s:True,20)
        results.append((np.asarray(result['points']),np.asarray(result['widths'])))
    assert len(results[0][0])>8
    for points,widths in results[1:]:
        np.testing.assert_array_equal(points,results[0][0]);np.testing.assert_array_equal(widths,results[0][1])

def test_native_queue_and_cancellation(inputs):
    field,normals=handles(inputs)
    cfg=trace_config();cfg.width_relative_tolerance=.3
    control=ft.StreamControl()
    with ThreadPoolExecutor(8) as pool:
        jobs=[pool.submit(ft.trace_stream,field,normals,[32,16,16],[1,0,0],
                         160,cfg,2,control,20,i) for i in range(8)]
        seen=set()
        while len(seen)<8:
            events=control.poll(100)
            for e in events:
                assert e['step']==0 and e['width']==20
                seen.add(e['row'])
            # Intentionally leave all eight native requests waiting.
        control.cancel()
        for job in jobs:
            result=job.result(timeout=5)
            assert result['reason']=='observer_stop'
            assert len(result['points'])==1

def test_seeds_are_core_owned_and_have_width(inputs):
    field,normals=handles(inputs);cfg=chunk_config()
    seeds=ft.chunk_seeds(field,normals,[0,0,0],cfg)
    assert len(seeds['points_base'])>0
    assert np.all(seeds['points_base']>=0)
    assert np.all(seeds['points_base']<cfg.core_base)
    np.testing.assert_allclose(seeds['widths_base'],20)

def test_ct_sampling_scales_to_its_level_and_orders_zyx():
    class Fake:
        def sample(self,p,order):
            np.testing.assert_array_equal(p,[[75,50,25]])
            assert order==0
            return np.array([17],np.uint8)
    ct=NativeCT.__new__(NativeCT);ct.reader=Fake();ct.scale=4.
    np.testing.assert_array_equal(ct.outside([[100,200,300]]),[False])

def test_storage_and_policy_sampling(tmp_path):
    points=np.array([[0,0,0],[16,0,0],[32,0,0]])
    p,w,c=uniform_path(points,[20,20,20],[0,1,2])
    np.testing.assert_array_equal(p[:,0],[0,8,16,24,32])
    page=tmp_path/'a.msgpack.zst'
    pieces=[dict(id=7,points_base=p.tolist(),width_history_base=w.tolist(),cost=c.tolist())]
    save_page(page,pieces)
    assert read_page(page)['pieces']==pieces
