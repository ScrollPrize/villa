"""Production winding optimizer and fixed-assignment adapter regressions."""
import os
import uuid
import numpy as np
import pytest

from vesuvius.neural_tracing.fiber_trace_3d.fiber_linear_irls import solve_l1
from vesuvius.neural_tracing.fiber_trace_3d.fiber_flow_uv import saved_assignment_inputs


def test_linear_irls_recovers_integer_chain_without_wrapping():
    # Inconsistent redundant measurement avoids exact-CG zero residuals while
    # exercising robust, nonwrapped winding distances spanning several turns.
    a=np.array([0,1,2,0]);b=np.array([1,2,3,3])
    target=np.array([1.,2.,-1.,2.1]);weight=np.array([1.,1.,1.,.1])
    x,residual=solve_l1(4,a,b,target,weight,np.zeros(4),1e-5,
                      dev='cpu',irls=5,cg_tolerance=1e-9,log=lambda _:None)
    assert np.isfinite(x).all() and np.isfinite(residual).all()
    # Historic epsilon=.05 smoothing distributes .005 to each strong edge.
    np.testing.assert_allclose(np.diff(x),target[:3]+.005,atol=2e-6)
    np.testing.assert_allclose(residual,np.abs(x[b]-x[a]-target),atol=1e-6)


def test_linear_irls_runs_the_cg_until_every_node_is_within_the_tolerance():
    # A chain of 200 nodes needs about 200 CG iterations; no iteration limit holds it short.
    n=200;a=np.arange(n-1);b=a+1;target=np.ones(n-1);weight=np.ones(n-1)
    stats={}
    x,_=solve_l1(n,a,b,target,weight,np.zeros(n),1e-6,dev='cpu',irls=2,cg_tolerance=1e-6,check_every=10,log=lambda _:None,stats=stats)
    assert x.dtype==np.float64
    assert len(stats['node_update'])==3 and stats['largest_node_update']<=1e-6
    assert stats['largest_cg_iterations']>=100 and stats['total_cg_iterations']==sum(stats['cg_iterations'])
    assert stats['largest_solution_range']==pytest.approx(n-1,abs=.1)
    with pytest.raises(ValueError,match='cg_tolerance'):
        solve_l1(n,a,b,target,weight,np.zeros(n),1e-6,dev='cpu',irls=1,cg_tolerance=0,log=lambda _:None)


def test_uv_can_explicitly_retain_all_components():
    d=dict(source_id=np.array(['a','b','c']),family=np.array([0,1,0]),start=np.zeros(3),
        end=np.ones(3)*10,node_ds=np.array([[0.,-10],[0,10],[0,10]]),links=np.empty((0,4)),
        i=np.array([0]),j=np.array([1]),ds_a=np.array([-3.]),ds_b=np.array([4.]),
        distance=np.array([.5]),sign=np.ones(1),parallel=np.zeros(1,bool))
    s=dict(source_id=d['source_id'],component=np.array([0,0,1]),winding=np.array([-4,-3,99]))
    out,labels=saved_assignment_inputs(d,s,'all')
    np.testing.assert_array_equal(out['source_id'],d['source_id'])
    np.testing.assert_array_equal(labels,s['winding'])


def test_uv_direct_child_passes_owned_arrays_to_solver_without_staging(tmp_path,monkeypatch):
    """Preparation and solve are one process, not NPZ-mediated subprocesses."""
    import vc_object_store
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_wgraph_geometry as adapter
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_wgraph_stages as stages
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_min_flow_full as full
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_flow_uv as uv
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_uv_native_prepare as native
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_graph_store as graph_store
    from types import SimpleNamespace
    ids=np.array(['first','second','unsupported'])
    graph=SimpleNamespace(ids=ids,event_ids=np.array([1]))
    events=dict(i=np.array([0]),j=np.array([1]),parallel=np.array([False]))
    chosen=np.array([0,1]);prepared=dict(source_id=ids[:2],i=events['i'])
    selection=dict(retained=2,global_integer_shift=5)
    config=dict(database='winding.vcobj',result_store='uv.vcobj',output_root=str(tmp_path/'work'),
                workers=7,component_selection='all',parameters=dict(uv_optimizer='gauss_newton_cg'))
    input_source=dict(store_uuid='source-store',generation='source-generation',commit_sequence=9)
    class InputReader:
        def __init__(self,path):assert path=='winding.vcobj'
        def __enter__(self):return self
        def __exit__(self,*args):return False
        source=input_source
    def forbidden(*args,**kwargs):raise AssertionError('Direct preparation must not stage/reread tensor files or use Python event batches')
    class Paths:
        def __init__(self,*args,**kwargs):forbidden()
        @classmethod
        def from_store(cls,c,selected):
            assert c['normal_sign_run_uuid']=='sign-run'
            assert c['input_store']=='winding.vcobj'
            assert c['input_source'] is input_source
            assert c['working_volume']=='measured-volume'
            np.testing.assert_array_equal(selected,ids)
            value=cls.__new__(cls);value.ids=ids;value.catalog={};value.xyz=np.zeros((6,3))
            return value
        def bind_graph(self,value):assert value is graph
    def native_events(paths,value,**kwargs):
        assert isinstance(paths,Paths) and value is graph
        assert kwargs==dict(workers=7,node_mask=None)
        return events,chosen
    def prepare_data(c,data,labels,paths,**kwargs):
        assert data is events and isinstance(paths,Paths)
        assert kwargs==dict(supported_input=True)
        assert c['workers']==7 and c['input_store']=='winding.vcobj'
        assert 'packed_geometry' not in c
        np.testing.assert_array_equal(labels,[2,3])
        return prepared,selection
    def solve(c,data,selected):
        assert data is prepared and selected is selection
        assert selected['input_fibers']==3
        assert c['input_run_uuid']=='winding-run'
        assert c['result_store']=='uv.vcobj'
        assert c['input_source'] is input_source
        assert c['write_solver_checkpoints'] is False
        return dict(run_uuid='new-uv-run',assignments_fixed=True)
    monkeypatch.setattr(adapter,'_prepare',forbidden)
    monkeypatch.setattr(vc_object_store,'CollectionReader',InputReader)
    monkeypatch.setattr(adapter,'_input_lineage',lambda *args:dict(classification='class-run',normal_sign='sign-run'))
    monkeypatch.setattr(stages,'_selected_run',lambda *args:'winding-run')
    def fiber_columns(database,run,selected,**kwargs):
        assert database=='winding.vcobj'
        np.testing.assert_array_equal(selected,ids)
        if run=='class-run':return dict(family=np.array([0,1,0]),enabled=np.ones(3,dtype=np.int64))
        if run=='sign-run':return dict(normal_sign=np.ones(3,dtype=np.int64))
        assert run=='winding-run'
        return dict(selected_winding=np.array([2,3,9]),component=np.array([0,0,1]))
    monkeypatch.setattr(stages,'_fiber_columns',fiber_columns)
    # The graph is read from the store the sign run pinned as its geometry input.
    pinned=dict(role='input_0',store_uuid=str(uuid.UUID(int=1)),generation_uuid=uuid.UUID(int=2).bytes,commit_sequence=4)
    def run_inputs(database,run):
        assert database=='winding.vcobj' and run=='sign-run'
        return [pinned,dict(pinned,role='input_1')]
    def base_database(c,prior_source):
        assert prior_source==dict(store_uuid=str(uuid.UUID(int=1)),generation=str(uuid.UUID(int=2)),commit_sequence=4)
        return 'source.vcobj'
    monkeypatch.setattr(stages,'_run_inputs',run_inputs)
    monkeypatch.setattr(stages,'_base_database',base_database)
    monkeypatch.setattr(stages,'_graph',lambda *args:graph)
    monkeypatch.setattr(graph_store,'workflow_volume',lambda *args:'measured-volume')
    monkeypatch.setattr(full,'PackedPaths',Paths);monkeypatch.setattr(full,'event_batches',forbidden)
    monkeypatch.setattr(native,'prepare_events',native_events)
    monkeypatch.setattr(uv,'prepare_data',prepare_data);monkeypatch.setattr(uv,'solve',solve)
    monkeypatch.setattr(np,'savez',forbidden);monkeypatch.setattr(np,'save',forbidden)
    monkeypatch.setattr(np,'load',forbidden);monkeypatch.setattr(np,'memmap',forbidden)
    monkeypatch.setattr(np.lib.format,'open_memmap',forbidden)
    # Real timing/selection reports are small JSON metadata and remain allowed.
    (tmp_path/'work').mkdir()
    result=adapter._solve_uv_direct(config)
    assert result==dict(run_uuid='new-uv-run',assignments_fixed=True)
    assert not list((tmp_path/'work').glob('*.npz'))


def test_uv_launcher_acquires_managed_process_before_preparation(tmp_path,monkeypatch):
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_wgraph_geometry as adapter
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_wgraph_stages as stages
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_normal_sign as normal
    config=dict(database='source.vcobj',result_store='uv.vcobj',output_root=str(tmp_path/'work'),
                devices='3',workers=32,gpu_manager=dict(exclusive=False))
    observed=[]
    monkeypatch.setattr(stages,'_selected_run',lambda *args:'winding-run')
    monkeypatch.setattr(adapter,'_input_lineage',lambda *args:observed.append('lineage'))
    def forbidden(*args,**kwargs):raise AssertionError('Parent process must not construct solver tensors')
    monkeypatch.setattr(adapter,'_prepare',forbidden)
    def launch(settings,module,source):
        assert observed==['lineage']
        assert settings==dict(config,stage_mode='uv_direct')
        assert module==adapter.__name__ and source==adapter.__file__
        assert not any(isinstance(value,np.ndarray) for value in settings.values())
        return dict(run_uuid='uv-run')
    monkeypatch.setattr(normal,'launch_tensor_solve',launch)
    assert adapter._run_uv(config)==dict(result_store='uv.vcobj',run_uuid='uv-run',solver_summary=dict(run_uuid='uv-run'))


def test_packed_priors_match_original_polyline_sampling(tmp_path):
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_min_flow import Seam
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_min_flow_full import PackedPaths,KEY_DTYPE,PACKED_GEOMETRY_FORMAT
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_packed_priors import geometry_priors,fixed_targets
    axis=np.array([[0.,0,-20],[0,0,20]])
    seam=Seam(axis)
    curves=[np.array([[3.,-4,1],[4,-2,2],[3,2,3],[2,4,4]]),
            np.array([[7.,0,1],[7,0,3],[7,1,8]])]
    ids=np.array(['a','b']);offset=np.r_[0,np.cumsum(list(map(len,curves)))]
    keys=np.empty(offset[-1],KEY_DTYPE);turns=np.empty(offset[-1],np.int64)
    for i,xyz in enumerate(curves):
        sl=slice(offset[i],offset[i+1]);keys['source'][sl]=i
        keys['arc'][sl]=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
        turns[sl]=seam.polyline(xyz)
    np.savez(tmp_path/'catalog.npz',format_version=PACKED_GEOMETRY_FORMAT,volume='volume',
             source_id=ids,point_offset=offset,axis=axis)
    np.save(tmp_path/'keys.npy',keys);np.save(tmp_path/'xyz.npy',np.concatenate(curves));np.save(tmp_path/'turns.npy',turns)
    paths=PackedPaths(tmp_path)
    result=geometry_priors(paths,ids,np.array([0,1]),spacing=2.,batch_fibers=1,batch_samples=2)
    for i,xyz in enumerate(curves):
        arc=keys['arc'][offset[i]:offset[i+1]]
        samples=np.linspace(0,arc[-1],max(2,int(np.ceil(arc[-1]/2.))+1))
        selected=result['sample_owner']==i
        np.testing.assert_allclose(result['sample_arc'][selected],samples,atol=2e-15)
        positions,_=paths.at_many(np.full(len(samples),ids[i]),samples)
        np.testing.assert_allclose(result['sample_z'][selected],positions[:,2],atol=2e-15)
        assert result['radii'][i]==np.median(np.linalg.norm(seam.relative(xyz),axis=1))
        assert result['minimum_turn'][i]==turns[offset[i]:offset[i+1]].min()
        assert result['maximum_turn'][i]==turns[offset[i]:offset[i+1]].max()
    data=dict(source_id=ids,i=np.array([0,1,0]),j=np.array([1,0,1]),
              ds_a=np.array([1.,2.,3.]),ds_b=np.array([2.,1.,4.]))
    paths.data=data;labels=np.array([2.,3.])
    a,ta=paths.ends('a');b,tb=paths.ends('b')
    expected=labels[data['j']]-labels[data['i']]+tb-ta-paths.seam.segments(a,b)
    np.testing.assert_array_equal(fixed_targets(paths,data,labels,batch_size=1),expected)


@pytest.mark.parametrize('devices',['0','1'])
@pytest.mark.parametrize('exclusive',[False,True])
def test_winding_stage_uses_typed_inputs_and_writes_referenced_results(tmp_path,monkeypatch,devices,exclusive):
    import uuid
    from pathlib import Path
    from vc_object_store import CollectionReader
    from .fiber_graph_fixture import measured_store,uid
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_graph_store import write_results,PREFIX
    from types import SimpleNamespace
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_normal_sign as normal
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_linear_irls as linear,fiber_packed_priors as priors
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_wgraph_geometry as adapter
    graph=measured_store(tmp_path,[(0,10,20,False,.5)])
    ids=np.array([uid(10),uid(20)])
    classified=tmp_path/'classified.vcobj';signed=tmp_path/'signed.vcobj'
    classification_run=write_results(classified,[graph],'classification','test',{'fibers':[
        dict(fiber_uuid=fid,enabled=1,family=i) for i,fid in enumerate(ids)]})
    sign_run=write_results(signed,[classified],'normal_sign','test',{'fibers':[
        dict(fiber_uuid=fid,normal_sign=-1,sign_probability=.1) for fid in ids]},input_runs=[classification_run])
    native_graph=SimpleNamespace(i=np.array([0]),j=np.array([1]),arc_a=np.array([0.]),arc_b=np.array([0.]),
        distance=np.array([.5]),parallel=np.array([False]),normal_a=np.ones((1,3)),normal_b=np.ones((1,3)),
        connector=np.ones((1,3)),valid_a=np.array([True]),valid_b=np.array([True]),valid_connector=np.array([True]))
    paths=SimpleNamespace(graph_index=np.array([0,1]))
    def inputs(settings,source,selected,*,stage,**kwargs):
        assert settings['database']==str(signed)
        assert settings['graph_cache']==str(tmp_path/'graph-cache')
        assert selected==dict(classification=classification_run,normal_sign=sign_run)
        assert stage=='winding'
        return native_graph,paths,ids,np.array([0,1]),np.array([-1,-1]),{}
    class NativeGeometry:
        def prepare_winding_graph(self,*args,**kwargs):
            assert args[0] is native_graph.i
            np.testing.assert_array_equal(args[2],[0,1])
            np.testing.assert_array_equal(args[3],[0,1])
            np.testing.assert_array_equal(args[4],[-1,-1])
            return dict(a=np.array([0]),b=np.array([1]),target=np.array([0.]),weight=np.array([1.]),read=1,used=1,expanded=1)
    def managed(settings,module,source):
        assert settings['devices']==devices
        assert settings['gpu_manager']['exclusive'] is exclusive
        assert settings['stage_mode']=='winding_direct'
        assert module==adapter.__name__ and source==adapter.__file__
        return adapter.solve(settings)
    def solve(*args,**kwargs):
        assert args[0]==2
        np.testing.assert_array_equal(args[1],[0]);np.testing.assert_array_equal(args[2],[1])
        kwargs['stats'].update(largest_node_update=0.,largest_solution_range=.01,largest_cg_iterations=1,total_cg_iterations=1)
        return np.array([4.01,4.02]),np.array([.01])
    def forbidden(*args,**kwargs):raise AssertionError('Production winding arrays must not pass through tensor files')
    monkeypatch.setattr(adapter,'_read_winding_inputs',inputs)
    monkeypatch.setattr(priors,'_geometry',lambda value:NativeGeometry() if value is paths else forbidden())
    monkeypatch.setattr(linear,'solve_l1',solve)
    monkeypatch.setattr(normal,'launch_tensor_solve',managed)
    monkeypatch.setattr(np,'savez',forbidden);monkeypatch.setattr(np,'save',forbidden)
    monkeypatch.setattr(np,'load',forbidden);monkeypatch.setattr(np,'memmap',forbidden)
    monkeypatch.setattr(np.lib.format,'open_memmap',forbidden)
    output=tmp_path/'winding.vcobj'
    result=adapter.run_stage('winding',dict(database=str(signed),result_store=str(output),
        output_root=str(tmp_path/'work'),graph_cache=str(tmp_path/'graph-cache'),devices=devices,
        gpu_manager=dict(exclusive=exclusive)))
    with CollectionReader(str(output)) as store:
        assert len(store.objects('fiber'))==2
        definitions={t['name']:t for t in store.extension_tables()}
        columns=[c['name'] for c in definitions[PREFIX+'fibers']['columns']]
        rows=[dict(zip(columns,row)) for row in store.extension_rows(PREFIX+'fibers')
              if row[1]==uuid.UUID(result['run_uuid']).bytes]
        rows.sort(key=lambda row:row['fiber_uuid'])
        assert len(rows)==2
        assert [r['selected_winding'] for r in rows]==[4,4]
        assert [r['winding_mean'] for r in rows]==[4.01,4.02]
        columns=[c['name'] for c in definitions[PREFIX+'inputs']['columns']]
        inputs=[dict(zip(columns,row)) for row in store.extension_rows(PREFIX+'inputs')]
        assert any(r['input_run_uuid']==uuid.UUID(sign_run).bytes for r in inputs)


def test_current_graph_reader_ignores_obsolete_numeric_cache(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_wgraph_stages as stages
    root=tmp_path/'obsolete-cache';root.mkdir()
    (root/'manifest.json').write_text('{"obsolete":true}')
    graph=SimpleNamespace(ids=np.array(['a','b']),event_ids=np.array([7]))
    class NativeGraph:
        def __new__(cls,path,**kwargs):
            assert path=='source.vcobj' and kwargs==dict(workers=11,progress=True)
            return graph
        @classmethod
        def cached(cls,*args,**kwargs):raise AssertionError('Solver must not load a numeric graph cache')
    def forbidden(*args,**kwargs):raise AssertionError('Solver must not create/load numeric graph files')
    monkeypatch.setattr(stages,'FiberGraph',NativeGraph)
    monkeypatch.setattr(np,'save',forbidden);monkeypatch.setattr(np,'savez',forbidden)
    monkeypatch.setattr(np,'load',forbidden);monkeypatch.setattr(np,'memmap',forbidden)
    monkeypatch.setattr(np.lib.format,'open_memmap',forbidden)
    assert stages._graph(dict(graph_cache=str(root),workers=11),'source.vcobj') is graph
    assert list(root.iterdir())==[root/'manifest.json']


def test_packed_worker_reuses_graph_cache_without_readback(tmp_path,monkeypatch):
    from .fiber_graph_fixture import measured_store
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_min_flow_full as full
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_graph_store import FiberGraph
    source=measured_store(tmp_path,[(0,10,20,False,.5)])
    cache=tmp_path/'shared-columns'
    FiberGraph(source).save_cache(cache)
    def forbidden(*args,**kwargs):raise AssertionError('Unexpected full graph readback')
    monkeypatch.setattr(FiberGraph,'__init__',forbidden)
    geo=tmp_path/'work'/'geometry';geo.mkdir(parents=True)
    np.save(geo/'graph_index.npy',np.array([0,1]))
    class Paths:
        root=geo
        def bind_graph(self,graph,index):
            np.testing.assert_array_equal(index,[0,1])
    monkeypatch.setattr(full,'PackedPaths',lambda *args,**kwargs:Paths())
    full._init(dict(database=str(source),output_root=str(tmp_path/'work'),graph_cache=str(cache)),'constraints')
    assert len(full._worker[2].event_ids)==1
    assert not (tmp_path/'work'/'constraint_columns').exists()


@pytest.mark.parametrize('exclusive',[False,True])
def test_wrapped_stage_preserves_explicit_exclusive_setting(tmp_path,exclusive):
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_wgraph_stages import _solver_config
    config=_solver_config(dict(gpu_manager=dict(exclusive=exclusive)),tmp_path)
    assert config['gpu_manager']['exclusive'] is exclusive
    assert _solver_config({},tmp_path)['gpu_manager']['exclusive'] is False


@pytest.mark.cuda
@pytest.mark.skipif(not os.environ.get('VILLA_GPU_MANAGER_GRANT'),reason='CUDA smoke requires a managed GPU grant')
def test_linear_irls_cuda_matches_cpu():
    import torch
    if not torch.cuda.is_available():pytest.skip('CUDA is unavailable in this managed environment')
    args=(4,np.array([0,1,2,0]),np.array([1,2,3,3]),np.array([1.,2.,-1.,2.1]),
          np.array([1.,1.,1.,.1]),np.zeros(4),1e-5)
    cpu,cr=solve_l1(*args,dev='cpu',irls=5,cg_tolerance=1e-9,log=lambda _:None)
    gpu,gr=solve_l1(*args,dev='cuda',irls=5,cg_tolerance=1e-9,log=lambda _:None)
    assert np.isfinite(gpu).all() and np.isfinite(gr).all()
    # The global additive gauge is immaterial; compare all relative positions.
    np.testing.assert_allclose(gpu-gpu.mean(),cpu-cpu.mean(),atol=5e-5,rtol=5e-5)
    np.testing.assert_allclose(gr,cr,atol=5e-5,rtol=5e-5)


def test_explicit_run_selectors_cannot_mix_classification_sign_and_winding(tmp_path,monkeypatch):
    from .fiber_graph_fixture import measured_store
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_graph_store import write_results,FiberGraph
    from vesuvius.neural_tracing.fiber_trace_3d import fiber_wgraph_geometry as adapter
    graph=measured_store(tmp_path,[(0,10,20,False,.5)])
    previous=graph
    runs={}
    for name,stage,parent in [('c1','classification',None),('s1','normal_sign','c1'),
                              ('w1','winding','s1'),('c2','classification',None),
                              ('s2','normal_sign','c2')]:
        output=tmp_path/(name+'.vcobj')
        runs[name]=write_results(output,[previous],stage,'test',{'fibers':[]},
                                input_runs=[runs[parent] if parent else None])
        previous=output
    def forbidden(*args,**kwargs):raise AssertionError('Lineage check must precede graph preparation')
    monkeypatch.setattr(FiberGraph,'__init__',forbidden)
    config=dict(database=str(previous),output_root=str(tmp_path/'work'))
    # Multiple classification/sign runs exist; winding resolves its exact pins.
    assert adapter._input_lineage(config,runs['w1'])==dict(classification=runs['c1'],normal_sign=runs['s1'])
    with pytest.raises(ValueError,match='classification.*ancestry'):
        adapter._input_lineage(dict(config,classification_run_uuid=runs['c1'],normal_sign_run_uuid=runs['s2']))
    with pytest.raises(ValueError,match='normal-sign.*ancestry'):
        adapter._run_uv(dict(config,input_run_uuid=runs['w1'],normal_sign_run_uuid=runs['s2']))
    with pytest.raises(ValueError,match='classification.*ancestry'):
        adapter._run_uv(dict(config,input_run_uuid=runs['w1'],classification_run_uuid=runs['c2']))
    assert not (tmp_path/'work').exists()
