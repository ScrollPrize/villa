"""Native winding preparation preserves the existing measured L1 graph."""
from types import SimpleNamespace
import numpy as np
import pytest

from vc_object_store import PackedWindingGeometry,pack_winding_geometry,fiber_signed_order
from vesuvius.neural_tracing.fiber_trace_3d.fiber_min_flow import Seam,aggregate_l1_edges
from vesuvius.neural_tracing.fiber_trace_3d.fiber_min_flow_benchmark import graph as old_graph
from vesuvius.neural_tracing.fiber_trace_3d.fiber_min_flow_full import PackedPaths


def fixture():
    rng=np.random.default_rng(561)
    axis=np.array([[0.,0.,-50.],[0.,0.,50.]])
    theta=np.linspace(-3*np.pi/4,3*np.pi,81)
    curves=[np.column_stack((radius*np.cos(theta),radius*np.sin(theta),np.full(len(theta),z)))
            for radius,z in ((10.,0.),(12.,2.))]
    curves.append(np.array([[14.,0.,-5.],[14.,0.,0.],[14.,0.,5.]]))
    offsets=np.r_[0,np.cumsum([len(c) for c in curves])].astype(np.int64);xyz=np.concatenate(curves)
    packed=pack_winding_geometry(offsets,xyz,axis,workers=1)
    paths=object.__new__(PackedPaths);paths.ids=np.array(['a','b','c']);paths.offset=offsets
    paths.xyz=xyz;paths.turns=packed['turns'];paths.keys=dict(arc=packed['arc'],source=packed['source'])
    paths.seam=Seam(axis);paths.data=None;paths._initialize_index()
    family=np.array([0,0,1],np.int64);signs=np.array([1,-1,1],np.int64)
    mapping=np.array([0,1,2,-1],np.int64)
    n=421;endpoints=rng.integers(0,4,size=(n,2),dtype=np.int64)
    lengths=np.r_[paths.keys['arc'][offsets[1:]-1],1.]
    arcs=rng.random((n,2))*lengths[endpoints]
    normals_a=rng.normal(size=(n,3));normals_b=rng.normal(size=(n,3))
    normals_a/=np.linalg.norm(normals_a,axis=1)[:,None];normals_b/=np.linalg.norm(normals_b,axis=1)[:,None]
    connector=rng.normal(size=(n,3));connector[::17]=0
    parallel=rng.random(n)<.5
    data=SimpleNamespace(i=endpoints[:,0],j=endpoints[:,1],arc_a=arcs[:,0],arc_b=arcs[:,1],
        distance=rng.integers(0,81,size=n).astype(float)/16,parallel=parallel,
        normal_a=normals_a,normal_b=normals_b,connector=connector,
        valid_a=rng.random(n)>.05,valid_b=rng.random(n)>.05,valid_connector=rng.random(n)>.05)
    native=PackedWindingGeometry(offsets,packed['arc'],xyz,packed['turns'],axis,-np.pi/2)
    return paths,native,data,mapping,family,signs


def signed_reference(connector,a,b):
    length=np.linalg.norm(connector,axis=1);unit=connector/np.maximum(length[:,None],1e-12)
    sa=-np.sum(unit*a,axis=1);sb=-np.sum(unit*b,axis=1)
    known=(sa*sb>0)&(np.minimum(abs(sa),abs(sb))>=.1)&(length>0)
    return np.where(known,np.sign(sa),0).astype(np.float32)


def reference(paths,data,mapping,family,signs,config):
    parts=[];used=expanded=0;n=len(data.i)
    for first in range(0,n,config['constraint_batch']):
        batches=[];last=min(n,first+config['constraint_batch'])
        for begin in range(first,last,config['read_batch']):
            sl=slice(begin,min(last,begin+config['read_batch']))
            a=mapping[data.i[sl]];b=mapping[data.j[sl]];par=data.parallel[sl]
            keep=(a>=0)&(b>=0)&data.valid_a[sl]&data.valid_b[sl]&data.valid_connector[sl]
            keep&=par==(family[a.clip(0)]==family[b.clip(0)])
            a=a[keep];b=b[keep]
            if not len(a):continue
            d=dict(i=a,j=b,ds_a=data.arc_a[sl][keep],ds_b=data.arc_b[sl][keep],family=family,
                parallel=par[keep],distance=data.distance[sl][keep],
                sign=signed_reference(data.connector[sl][keep],data.normal_a[sl][keep]*signs[a,None],
                                      data.normal_b[sl][keep]*signs[b,None]))
            paths.data=d;g,transport=old_graph(config,d,paths)
            used+=int(transport['valid'].sum());expanded+=len(g['a'])
            batches.append(aggregate_l1_edges(**{key:g[key] for key in ('a','b','target','weight')}))
        if batches:parts.append(aggregate_l1_edges(**{key:np.concatenate([b[key] for b in batches]) for key in ('a','b','target','weight')}))
    return aggregate_l1_edges(**{key:np.concatenate([p[key] for p in parts]) for key in ('a','b','target','weight')}),used,expanded


@pytest.mark.parametrize('workers',[1,4])
@pytest.mark.parametrize('scale,offset,weight',[(1.,.5,1.),(1.03,.4,1.3)])
def test_native_winding_graph_matches_existing_partitioned_preparation(workers,scale,offset,weight):
    paths,native,data,mapping,family,signs=fixture()
    config=dict(constraint_batch=97,read_batch=19,lasagna_winding_scale=scale,
                perpendicular_offset=offset,perpendicular_relative_weight=weight)
    expected,used,expanded=reference(paths,data,mapping,family,signs,config)
    native_config=dict(config,perpendicular_weight=weight);native_config.pop('perpendicular_relative_weight')
    actual=native.prepare_winding_graph(data.i,data.j,mapping,family,signs,
        data.arc_a,data.arc_b,data.distance,data.parallel,data.normal_a,data.normal_b,data.connector,
        data.valid_a,data.valid_b,data.valid_connector,workers=workers,**native_config)
    for key in ('a','b','target'):np.testing.assert_array_equal(actual[key],expected[key])
    np.testing.assert_allclose(actual['weight'],expected['weight'],rtol=2e-15,atol=2e-15)
    if scale==1:np.testing.assert_array_equal(actual['weight'],expected['weight'])
    assert actual['read']==len(data.i) and actual['used']==used and actual['expanded']==expanded
    assert not actual['weight'].flags.writeable


@pytest.mark.parametrize('workers',[1,4])
def test_crossing_weighting_scales_each_arc_by_squareness_and_separation(workers):
    """The sign solve's rule, asked of the winding graph: |dot|^p * min(1, 1/d^2).

    The arcs themselves do not move - only what each crossing is worth - so the
    weighted preparation differs from the flat one by exactly the per-event
    factor, aggregated the same way.
    """
    paths,native,data,mapping,family,signs=fixture()
    common=dict(constraint_batch=97,read_batch=19,workers=workers,parallel_weight=1.,perpendicular_weight=1.)
    arguments=(data.i,data.j,mapping,family,signs,data.arc_a,data.arc_b,data.distance,data.parallel,
               data.normal_a,data.normal_b,data.connector,data.valid_a,data.valid_b,data.valid_connector)
    flat=native.prepare_winding_graph(*arguments,**common)
    weighted=native.prepare_winding_graph(*arguments,dot_weight_power=2.,damp_by_winding_distance=True,**common)
    # Same arcs, same targets: the weighting decides nothing about the relation.
    for key in ('a','b','target'):np.testing.assert_array_equal(weighted[key],flat[key])
    assert weighted['used']==flat['used'] and weighted['expanded']==flat['expanded']
    # Per event, the factor the sign solve would give it, aggregated per arc.
    scaled=SimpleNamespace(**{name:getattr(data,name) for name in
        ('i','j','arc_a','arc_b','distance','parallel','normal_a','normal_b','connector',
         'valid_a','valid_b','valid_connector')})
    dot=np.sum(data.normal_a*data.normal_b,axis=1)
    turns=np.abs(data.distance)
    factor=np.abs(dot)**2*np.where(turns>1.,1./np.maximum(turns*turns,1e-12),1.)
    expected=native.prepare_winding_graph(scaled.i,scaled.j,mapping,family,signs,scaled.arc_a,scaled.arc_b,
        scaled.distance,scaled.parallel,scaled.normal_a,scaled.normal_b,scaled.connector,
        scaled.valid_a,scaled.valid_b,scaled.valid_connector,dot_weight_power=2.,damp_by_winding_distance=True,**common)
    np.testing.assert_array_equal(weighted['weight'],expected['weight'])
    # A square, close crossing keeps its weight; everything else loses some.
    assert np.all(weighted['weight']<=flat['weight']+1e-12)
    assert np.any(weighted['weight']<flat['weight']-1e-12)
    assert 0 < factor.max() <= 1.
    # The per-type weight still scales on top of it.
    tenth=native.prepare_winding_graph(*arguments[:5],*arguments[5:],
        **dict(common,parallel_weight=.1),dot_weight_power=2.,damp_by_winding_distance=True)
    parallel_only=weighted['weight']!=tenth['weight']
    assert parallel_only.any()


def test_shared_native_signed_order_matches_numpy():
    _,_,data,_,_,_=fixture()
    np.testing.assert_array_equal(fiber_signed_order(data.connector,data.normal_a,data.normal_b),
                                  signed_reference(data.connector,data.normal_a,data.normal_b))


def filtered_events(data,mapping,family,signs):
    """The native builder's event filters, applied to the whole fixture."""
    a=mapping[data.i];b=mapping[data.j]
    keep=(a>=0)&(b>=0)&data.valid_a&data.valid_b&data.valid_connector
    keep&=data.parallel==(family[a.clip(0)]==family[b.clip(0)])
    a=a[keep];b=b[keep]
    return dict(i=a,j=b,ds_a=data.arc_a[keep],ds_b=data.arc_b[keep],family=family,parallel=data.parallel[keep],
                distance=data.distance[keep],sign=signed_reference(data.connector[keep],data.normal_a[keep]*signs[a,None],
                                                                  data.normal_b[keep]*signs[b,None]))


@pytest.mark.parametrize('workers',[1,4])
def test_native_enclosure_relations_match_python_reference(workers):
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_enclosure_graph import extract_relations
    paths,native,data,mapping,family,signs=fixture()
    d=filtered_events(data,mapping,family,signs);paths.data=d
    relations,rejected=extract_relations(d,paths)
    actual=native.prepare_winding_graph(data.i,data.j,mapping,family,signs,
        data.arc_a,data.arc_b,data.distance,data.parallel,data.normal_a,data.normal_b,data.connector,
        data.valid_a,data.valid_b,data.valid_connector,workers=workers,constraint_batch=97,read_batch=19,enclosures=True)
    expected=sorted((r['h'],r['v'],r['anchor_step']) for r in relations)
    assert list(zip(actual['enclosure_a'],actual['enclosure_b'],actual['enclosure_target']))==expected
    counts=actual['enclosure_counts']
    reasons=[r['reason'] for r in rejected]
    assert counts['accepted']==len(relations) and counts['pairs']==len(relations)+len(rejected)
    assert counts['one_sided']==reasons.count('one_sided') and counts['contradictory']==reasons.count('contradictory')
    assert counts['nonunique']==reasons.count('nonunique')
    assert counts['pairs']>0 and len(rejected)>0  # random evidence is mostly rejected; acceptance is tested below
    with pytest.raises(ValueError):  # no arc type at all is a configuration error
        native.prepare_winding_graph(data.i,data.j,mapping,family,signs,
            data.arc_a,data.arc_b,data.distance,data.parallel,data.normal_a,data.normal_b,data.connector,
            data.valid_a,data.valid_b,data.valid_connector,parallel_weight=0.,perpendicular_weight=0.)


@pytest.mark.parametrize('workers',[1,4])
def test_native_sign_constraints_state_each_signed_crossing_one_sided(workers):
    """Every signed perpendicular crossing bounds its pair's H->V step from one side: the same bound
    an enclosure needs from both, stated in node order with a side."""
    paths,native,data,mapping,family,signs=fixture()
    d=filtered_events(data,mapping,family,signs);paths.data=d
    a,ta=paths.ends('a');b,tb=paths.ends('b');connector=paths.seam.segments(a,b)
    expected={}
    for e,(i,j) in enumerate(zip(d['i'],d['j'])):
        if d['parallel'][e] or d['family'][i]==d['family'][j] or not d['sign'][e]:continue
        forward=d['family'][i]==0
        h,v=(int(i),int(j)) if forward else (int(j),int(i))
        sign=int(d['sign'][e])*(1 if forward else -1)
        shift=int(connector[e]-tb[e]+ta[e])*(1 if forward else -1)
        bound=shift if sign>0 else shift-1
        key=(h,v,sign,bound) if h<v else (v,h,-sign,-bound)
        expected[key]=expected.get(key,0.)+3.
    arguments=(data.i,data.j,mapping,family,signs,data.arc_a,data.arc_b,data.distance,data.parallel,
               data.normal_a,data.normal_b,data.connector,data.valid_a,data.valid_b,data.valid_connector)
    actual=native.prepare_winding_graph(*arguments,workers=workers,constraint_batch=97,read_batch=19,sign_weight=3.)
    got={(int(x),int(y),int(side),int(t)):float(w) for x,y,side,t,w in
         zip(actual['sign_a'],actual['sign_b'],actual['sign_side'],actual['sign_target'],actual['sign_weight'])}
    assert got==pytest.approx(expected) and len(expected)>0
    assert actual['sign_constraints']==sum(round(w/3.) for w in expected.values())
    assert all(x<y for x,y,_,_ in got)
    # The equations are unchanged by asking for sign constraints, and sign constraints alone are a valid request.
    plain=native.prepare_winding_graph(*arguments,workers=workers,constraint_batch=97,read_batch=19)
    for name in ('a','b','target','weight'):np.testing.assert_array_equal(actual[name],plain[name])
    assert 'sign_a' not in plain
    only=native.prepare_winding_graph(*arguments,workers=workers,parallel_weight=0.,perpendicular_weight=0.,sign_weight=1.)
    assert len(only['a'])==0 and len(only['sign_a'])==len(expected)
    # The evidence of the crossing scales its sign constraint like its equation.
    weighted=native.prepare_winding_graph(*arguments,workers=workers,sign_weight=3.,dot_weight_power=2.,damp_by_winding_distance=True)
    assert 0<float(np.sum(weighted['sign_weight']))<float(np.sum(actual['sign_weight']))


def test_native_enclosure_accepts_exact_pair_with_one_turn_apart_witnesses():
    """One outward and one inward witness whose anchors coincide one turn apart give an exact H->V step."""
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_enclosure_graph import extract_relations
    paths,native,data,mapping,family,signs=fixture()
    turn=2*np.pi*10.  # the H fixture fiber is a circle of radius 10: one turn returns to the same point
    data=SimpleNamespace(i=np.array([0,0]),j=np.array([2,2]),arc_a=np.array([1.,1.+turn]),arc_b=np.array([2.5,2.5]),
        distance=np.array([.3,.3]),parallel=np.array([False,False]),
        normal_a=np.array([[-1.,0,0],[1.,0,0]]),normal_b=np.array([[-1.,0,0],[1.,0,0]]),connector=np.array([[1.,0,0],[1.,0,0]]),
        valid_a=np.array([True,True]),valid_b=np.array([True,True]),valid_connector=np.array([True,True]))
    d=filtered_events(data,mapping,family,signs);paths.data=d
    assert d['sign'].tolist()==[1,-1]
    relations,rejected=extract_relations(d,paths)
    assert len(relations)==1 and not rejected and relations[0]['h']==0 and relations[0]['v']==2
    actual=native.prepare_winding_graph(data.i,data.j,mapping,family,signs,
        data.arc_a,data.arc_b,data.distance,data.parallel,data.normal_a,data.normal_b,data.connector,
        data.valid_a,data.valid_b,data.valid_connector,workers=1,enclosures=True)
    assert actual['enclosure_counts']=={'pairs':1,'accepted':1,'one_sided':0,'contradictory':0,'nonunique':0}
    assert actual['enclosure_a'].tolist()==[0] and actual['enclosure_b'].tolist()==[2]
    assert actual['enclosure_target'].tolist()==[relations[0]['anchor_step']]
    # Enclosures do not depend on the perpendicular weight: zero drops those arcs but keeps the relation.
    only=native.prepare_winding_graph(data.i,data.j,mapping,family,signs,
        data.arc_a,data.arc_b,data.distance,data.parallel,data.normal_a,data.normal_b,data.connector,
        data.valid_a,data.valid_b,data.valid_connector,workers=1,parallel_weight=0.,perpendicular_weight=0.,enclosures=True)
    assert only['used']==0 and len(only['a'])==0 and only['enclosure_target'].tolist()==actual['enclosure_target'].tolist()


def test_events_without_winding_distance_witness_enclosures_but_emit_no_arcs():
    """NaN distances (geometry-only extraction) give no automatic arc, still exact enclosure bounds."""
    from vesuvius.neural_tracing.fiber_trace_3d.fiber_enclosure_graph import extract_relations
    paths,native,data,mapping,family,signs=fixture()
    turn=2*np.pi*10.
    data=SimpleNamespace(i=np.array([0,0,0]),j=np.array([2,2,1]),arc_a=np.array([1.,1.+turn,3.]),arc_b=np.array([2.5,2.5,4.]),
        distance=np.array([np.nan,np.nan,np.nan]),parallel=np.array([False,False,True]),
        normal_a=np.array([[-1.,0,0],[1.,0,0],[0,1.,0]]),normal_b=np.array([[-1.,0,0],[1.,0,0],[0,1.,0]]),
        connector=np.array([[1.,0,0],[1.,0,0],[1.,0,0]]),
        valid_a=np.array([True]*3),valid_b=np.array([True]*3),valid_connector=np.array([True]*3))
    actual=native.prepare_winding_graph(data.i,data.j,mapping,family,signs,
        data.arc_a,data.arc_b,data.distance,data.parallel,data.normal_a,data.normal_b,data.connector,
        data.valid_a,data.valid_b,data.valid_connector,workers=1,enclosures=True)
    assert len(actual['a'])==0 and actual['used']==0 and actual['without_distance']==3
    assert actual['enclosure_counts']['accepted']==1 and actual['enclosure_a'].tolist()==[0] and actual['enclosure_b'].tolist()==[2]
    d=filtered_events(data,mapping,family,signs);paths.data=d
    relations,_=extract_relations(d,paths)
    assert actual['enclosure_target'].tolist()==[relations[0]['anchor_step']]
    with pytest.raises(ValueError):  # a negative distance is still an error
        bad=np.array([-1.,np.nan,np.nan])
        native.prepare_winding_graph(data.i,data.j,mapping,family,signs,data.arc_a,data.arc_b,bad,data.parallel,
            data.normal_a,data.normal_b,data.connector,data.valid_a,data.valid_b,data.valid_connector,workers=1)


def test_farther_floors_the_measured_separation_at_its_class():
    """A classifier's "farther" keeps the measured separation, floored two steps beyond the adjacent step on
    its side: from the H fiber V outside at least 2, V inside at least 3, a parallel pair at least 2."""
    paths,native,data,mapping,family,signs=fixture()
    arguments=(data.i,data.j,mapping,family,signs,data.arc_a,data.arc_b,data.distance,data.parallel,
               data.normal_a,data.normal_b,data.connector,data.valid_a,data.valid_b,data.valid_connector)
    plain=native.prepare_winding_graph(*arguments,workers=1,event_targets=True)
    farther=native.prepare_winding_graph(*arguments,workers=1,event_targets=True,farther=np.ones(len(data.i),bool))
    at=lambda result:{int(r):k for k,r in enumerate(result['event_row'])}
    pa,fa=at(plain),at(farther);rows=np.array(sorted(set(pa)&set(fa)),np.int64)
    pick=lambda result,at,key:np.asarray(result[key])[[at[r] for r in rows]]
    plain_target,farther_target=pick(plain,pa,'event_target'),pick(farther,fa,'event_target')
    unclamped=pick(plain,pa,'event_measured')  # the measured step before any floor
    moved=farther_target-plain_target
    # The floor moves a step by at most two steps; a step the plain floor already raised moves by exactly two.
    assert np.all(np.abs(moved)<=2+1e-9)
    clamped=np.abs(unclamped-plain_target)>1e-9
    np.testing.assert_allclose(np.abs(moved[clamped]),2.)
    assert clamped.sum()>=1 and (np.abs(moved)>0).sum()>clamped.sum()
    # And always away from the other fiber: the same direction as the plain target lies from the measured one.
    direction=np.sign(farther_target-unclamped)
    assert np.all(direction[np.abs(moved)>0]*moved[np.abs(moved)>0]>0)


def test_farther_only_calibration_leaves_the_other_rows_as_stated():
    """With calibrate_farther_only a calibration moves only the rows classed "farther"; without it, every signed
    perpendicular row."""
    paths,native,data,mapping,family,signs=fixture()
    arguments=(data.i,data.j,mapping,family,signs,data.arc_a,data.arc_b,data.distance,data.parallel,
               data.normal_a,data.normal_b,data.connector,data.valid_a,data.valid_b,data.valid_connector)
    farther=np.zeros(len(data.i),bool);farther[::3]=True
    run=lambda **kw:native.prepare_winding_graph(*arguments,workers=1,event_targets=True,farther=farther,**kw)
    at=lambda r:dict(zip(np.asarray(r['event_row']).tolist(),np.asarray(r['event_target']).tolist()))
    plain=at(run());shifted=at(run(calibration=(1.,3.,1.,3.),calibrate_farther_only=True));every=at(run(calibration=(1.,3.,1.,3.)))
    changed=[r for r in plain if plain[r]!=shifted[r]]
    assert changed and all(farther[r] for r in changed)
    assert len([r for r in plain if plain[r]!=every[r]])>len(changed)


def test_at_least_states_the_floor_one_sided_at_the_floor_weight():
    """A row without a distance but with an open class's floor (at_least) states a one-sided bound: the arcs a
    crossing at that separation would give, each one-sided, at the weight a crossing at the floor has (|dot|^power,
    min(1, 1/floor^2)). The row's own sign constraint is unchanged; at_least needs a sign weight."""
    paths,native,data,mapping,family,signs=fixture()
    floor=4.5;nan=np.full(len(data.i),np.nan)
    common=(data.i,data.j,mapping,family,signs,data.arc_a,data.arc_b)
    rest=(data.parallel,data.normal_a,data.normal_b,data.connector,data.valid_a,data.valid_b,data.valid_connector)
    kw=dict(workers=2,constraint_batch=97,read_batch=19,sign_weight=3.,dot_weight_power=2.,damp_by_winding_distance=True)
    signs_of=lambda r:{(int(x),int(y),int(s),int(t)):float(w) for x,y,s,t,w in
                       zip(r['sign_a'],r['sign_b'],r['sign_side'],r['sign_target'],r['sign_weight'])}
    plain=signs_of(native.prepare_winding_graph(*common,nan,*rest,**kw))
    bounded=signs_of(native.prepare_winding_graph(*common,nan,*rest,at_least=np.full(len(data.i),floor),**kw))
    at_floor=native.prepare_winding_graph(*common,np.full(len(data.i),floor),*rest,**kw)
    extra={k:w-plain.get(k,0.) for k,w in bounded.items() if w-plain.get(k,0.)>1e-12}
    assert all(bounded[k]>=w-1e-12 for k,w in plain.items())  # the own sign constraints stay
    assert extra and sum(extra.values())==pytest.approx(float(np.sum(at_floor['weight'])))
    arcs={(int(a),int(b),int(t)) for a,b,t in zip(at_floor['a'],at_floor['b'],at_floor['target'])}
    assert {(a,b,t) for a,b,_,t in extra}<=arcs
    with pytest.raises(ValueError,match='sign weight'):
        native.prepare_winding_graph(*common,nan,*rest,at_least=np.full(len(data.i),floor),workers=1)
