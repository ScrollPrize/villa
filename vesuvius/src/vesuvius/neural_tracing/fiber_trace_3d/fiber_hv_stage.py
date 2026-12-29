"""Second-stage whole-fiber H/V assignment after fixed normal-stage exclusions."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
import numpy as np
from lasagna.inference_provenance import atomic_write, sha256_file
from vesuvius.neural_tracing.tracers.shared.annotations.fiber_store import fiber_catalog, fibers_digest
from .fiber_normal_sign import launch_tensor_solve
from .fiber_graph_store import FiberGraph, store_digest, write_results


def probabilities(h,b):
    import torch
    p=h.sigmoid();q=b.sigmoid()
    return torch.stack(((1-q)*(1-p),(1-q)*p,q),dim=-1)  # H,V,broken


def losses(h,b,a,i,j,relation,cost,prior_weight,entropy_weight):
    import torch
    p=probabilities(h,b);s=2*h.sigmoid()-1;keep=1-b.sigmoid()
    pair=(keep[i]*keep[j]*(1-relation*s[i]*s[j])*.5).mean() if i.numel() else h.sum()*0
    prior=(keep*(1-a*s)*.5).mean()
    rejection=(p[:,2]*cost).mean()
    entropy=-(p*p.clamp_min(1e-12).log()).sum(-1).mean()
    return pair+prior_weight*prior+rejection+entropy_weight*entropy,pair,prior,rejection,entropy


def hard_metrics(probs,a,i,j,relation,lengths):
    """CPU readout also independently validates saved outputs; no vacuous success."""
    labels=np.argmax(probs,axis=1);kept=labels!=2
    edge_kept=kept[i]&kept[j];wrong=((labels[i]==labels[j])!=(relation>0))
    result=dict(h_fibers=int((labels==0).sum()),v_fibers=int((labels==1).sum()),
        newly_broken=int((labels==2).sum()),newly_broken_percent=float(100*(labels==2).mean()),
        retained_arc_percent=float(100*lengths[kept].sum()/lengths.sum()),
        ambiguous_percent=float(100*(probs.max(1)<.9).mean()),
        axial_agreement=float(np.mean(a[kept]*np.where(labels[kept]==1,1,-1))) if kept.any() else None)
    for name,mask in [('all',np.ones(len(i),bool)),('parallel',relation>0),('perpendicular',relation<0)]:
        total=int(mask.sum());retained=int((mask&edge_kept).sum());bad=int((mask&edge_kept&wrong).sum())
        result[name]=dict(events=total,retained=retained,violations=bad,
            retained_percent=100*retained/total if total else None,
            violation_percent=100*bad/retained if retained else None,
            violation_original_percent=100*bad/total if total else None)
    return result


def run_features(config):
    from .constraint_extraction import run_native_constraints
    native=(dict(config['native_config']) if isinstance(config['native_config'],dict)
            else json.loads(Path(config['native_config']).read_text()))
    from vesuvius.neural_tracing.tracers.shared.annotations.fiber_store import fiber_source_version
    def identity():
        pin=fiber_source_version(native['fibers'])
        return dict(fibers_digest=fibers_digest(native['fibers'],source_version=pin),
                    fiber_source=pin,umbilicus_sha256=sha256_file(native['umbilicus']))
    native.update(identity())
    root=Path(config['output_root']);root.mkdir(parents=True,exist_ok=True)
    frozen=root/'native_config.json';atomic_write(frozen,native,durable=False)
    run_native_constraints(frozen, config)
    if identity()!={key:native[key] for key in ('fibers_digest','fiber_source','umbilicus_sha256')}:
        target=Path(native['axial_prior_output']);target.rename(target.with_suffix('.invalid'))
        raise RuntimeError('Feature input changed during export')


@dataclass(frozen=True)
class AxialEvidence:
    """In-process scores for the exact immutable graph snapshot consumed."""
    source: dict
    ids: np.ndarray
    agreement: np.ndarray
    umbilicus_sha256: str


def axial_evidence(config, *, graph):
    """Evaluate current graph geometry, not an external evidence-file artifact."""
    from vc_object_store import fiber_axial_prior_columns
    from vesuvius.neural_tracing.tracers.shared.annotations.fiber_store import read_polyline_arrays
    native=config.get('native_config',{})
    if not isinstance(native,dict):native=json.loads(Path(native).read_text())
    umbilicus=config.get('umbilicus',native.get('umbilicus'))
    if not umbilicus:raise ValueError('Native axial priors require an umbilicus input')
    from .fiber_graph_store import volume_shape_zyx
    shape=volume_shape_zyx(dict(volume_locator=config.get('volume_locator',native.get('volume_locator'))))
    before=sha256_file(umbilicus);started=time.monotonic()
    ids,geometry=read_polyline_arrays(config['database'],graph.ids,volume=graph.volume,source_version=graph.source,
                                    workers=int(config.get('workers',32)),trusted_immutable='auto')
    if not np.array_equal(ids,graph.ids):raise ValueError('Axial geometry identity differs')
    print(json.dumps(dict(stage='axial_geometry_read',seconds=time.monotonic()-started,
        fibers=len(ids),points=len(geometry.values))),flush=True)
    phase=time.monotonic()
    agreement=fiber_axial_prior_columns(geometry.offsets,geometry.values,str(umbilicus),graph.volume,
        shape,float(native.get('axial_sample_spacing',16.)),
        int(config.get('workers',32)))
    # No point arrays survive this function. Only N scalar priors are needed
    # by the graph solve; all geometry and quadrature stay in native code.
    del geometry
    if sha256_file(umbilicus)!=before:raise ValueError('Umbilicus changed during axial prior computation')
    print(json.dumps(dict(stage='axial_priors_computed',seconds=time.monotonic()-phase,fibers=len(ids))),flush=True)
    return AxialEvidence(dict(graph.source),ids,agreement,before)


def verify_feature_source(database,feature, *, graph=None):
    """Bind cached scores to the actual fiber store used by the immutable constraint DB."""
    graph = FiberGraph(database) if graph is None else graph
    from .fiber_graph_store import snapshot_digest
    if snapshot_digest(graph.source) != store_digest(database):
        raise ValueError('Prepared graph belongs to another snapshot')
    from .fiber_graph_store import original_fiber_source
    source,pin=original_fiber_source(database)
    original_digest=fibers_digest(source,source_version=pin)
    if fibers_digest(database) != original_digest or original_digest != feature['fibers_digest']:
        raise ValueError('Axial/source fiber store content mismatch')
    if feature.get('fiber_source')!=pin:
        raise ValueError('Axial/source fiber source version differs or is missing; regenerate frozen evidence')
    if not np.array_equal(graph.ids, feature['source_ids']):
        raise ValueError('Constraint/feature IDs differ')
    return dict(fibers_digest=original_digest, fibers_checked=len(graph.ids),
                fiber_lengths_checked=len(graph.ids),fiber_source=pin,fiber_source_path=str(source))


def prepare(config, *, graph=None, return_arrays=False, feature=None):
    start=time.monotonic();database=Path(config['database'])
    features=Path(config['features']) if config.get('features') else None
    stage1=Path(config['stage1']) if config.get('stage1') else None
    signature=dict(version=1,database=store_digest(database),features=sha256_file(features) if features else None,stage1=sha256_file(stage1) if stage1 else None)
    cache=Path(config.get('tensor_cache',Path(config.get('output_root','.'))/'tensors.npz'));stamp=cache.with_suffix('.json')
    feature=json.loads(features.read_text()) if feature is None else feature
    if feature['format']!='fiber-axial-priors' or feature['version']!=1:raise ValueError('Wrong axial features')
    if not return_arrays and cache.exists() and stamp.exists() and json.loads(stamp.read_text())['signature']==signature:return
    graph = FiberGraph(database) if graph is None else graph
    verify_feature_source(database,feature,graph=graph)
    if stage1:
        prior_summary=json.loads((stage1.parent/'summary.json').read_text())
        if prior_summary['input']['signature']['database_sha256']!=signature['database']:raise ValueError('Stage1/DB mismatch')
    inherited=np.zeros(len(graph.ids),dtype=bool)
    if stage1:
        with np.load(stage1,allow_pickle=False) as initial:
            if not np.array_equal(graph.ids,initial['ids']):raise ValueError('Stage1 IDs mismatch')
            inherited=initial['broken'].copy()
    data,stats=_prepare_columns(graph,feature['source_ids'],feature['agreement'],inherited,
        signature,dict(fibers_digest=feature['fibers_digest'],umbilicus_sha256=feature['umbilicus_sha256']),start)
    if return_arrays:return data,stats
    cache.parent.mkdir(parents=True,exist_ok=True)
    temporary=cache.with_suffix('.partial.npz')
    np.savez(temporary,**data);temporary.replace(cache)
    atomic_write(stamp,stats,durable=False);print('H/V preparation '+json.dumps(stats),flush=True)


def prepare_evidence(config, evidence, *, graph):
    """Admit native in-process evidence with snapshot and ordered-ID checks."""
    from vc_object_store import CollectionReader
    if not isinstance(evidence,AxialEvidence):raise TypeError('Expected in-process AxialEvidence')
    start=time.monotonic()
    with CollectionReader(str(config['database'])) as store:
        if store.source!=graph.source or evidence.source!=graph.source:
            raise ValueError('Axial evidence belongs to another graph snapshot')
    if config.get('stage1'):raise ValueError('In-process H/V evidence precedes normal-sign alignment')
    from .fiber_graph_store import snapshot_digest
    signature=dict(version=1,database=snapshot_digest(graph.source),features=None,stage1=None)
    return _prepare_columns(graph,evidence.ids,evidence.agreement,np.zeros(len(graph.ids),bool),
        signature,dict(source=evidence.source,umbilicus_sha256=evidence.umbilicus_sha256),start)


def _prepare_columns(graph, evidence_ids, agreement, inherited, signature, feature_identity, start):
    """Shared numerical preparation for validated file and in-process evidence."""
    ids,lengths=graph.ids,graph.lengths
    if not len(ids) or not np.all(ids[1:]>ids[:-1]):raise ValueError('Expected nonempty ascending source IDs')
    if not np.array_equal(ids,evidence_ids):raise ValueError('Axial IDs mismatch')
    a=np.asarray(agreement,np.float32)
    if a.shape!=ids.shape or not np.isfinite(a).all() or np.any(abs(a)>1.00001):raise ValueError('Invalid axial scores')
    relation=np.where(graph.parallel,1.,-1.)
    ties=int((relation==0).sum());original_parallel=int((relation>0).sum());original_perp=int((relation<0).sum())
    keep=~inherited[graph.i]&~inherited[graph.j]&(relation!=0)
    active=np.flatnonzero(~inherited)
    if not len(active):raise ValueError('No active fibers remain after stage1')
    remap=np.full(len(ids),-1,np.int64);remap[active]=np.arange(len(active))
    i=remap[graph.i[keep]];j=remap[graph.j[keep]]
    degree=(np.bincount(i,minlength=len(active))+np.bincount(j,minlength=len(active))).astype(np.float32)
    data=dict(ids=ids,active=active,inherited=inherited,a=a[active],lengths=lengths[active],i=i,j=j,
              relation=relation[keep].astype(np.float32),degree=degree)
    stats=dict(signature=signature,feature_identity=feature_identity,
               all_fibers=len(ids),inherited_broken=int(inherited.sum()),active_fibers=len(active),active_events=len(i),
               original_parallel=original_parallel,original_perpendicular=original_perp,tied_events_skipped=ties,
               isolated_active_fibers=int((degree==0).sum()),seconds=time.monotonic()-start)
    return data,stats


def readout_metrics(probs,data,stats):
    m=hard_metrics(probs,data['a'],data['i'],data['j'],data['relation'],data['lengths'])
    m['total_broken']=stats['inherited_broken']+m['newly_broken']
    m['total_broken_percent']=100*m['total_broken']/stats['all_fibers']
    for name in ('parallel','perpendicular'):
        original=stats['original_'+name]
        m[name]['retained_of_pre_stage1_percent']=100*m[name]['retained']/original if original else None
    return m


def solve(config):
    if config.get('optimizer')=='wrapped_irls':
        from .fiber_wrapped_stages import solve_stage
        return solve_stage(config,'classification')
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Production H/V optimization requires CUDA')
    torch.set_num_threads(4);torch.manual_seed(config.get('seed',0));torch.use_deterministic_algorithms(True)
    d=np.load(config['tensor_cache']);device='cuda:0'
    a,i,j,r,degree=[torch.from_numpy(d[k]).to(device) for k in ('a','i','j','relation','degree')]
    root=Path(config['output_root']);root.mkdir(parents=True,exist_ok=True)
    if (root/'summary.json').exists():raise FileExistsError('Completed H/V output exists')
    initial=torch.where(a==0,torch.full_like(a,.001),2*a)
    stats=json.loads(Path(config['tensor_cache']).with_suffix('.json').read_text())
    def readout(p):
        return readout_metrics(p,d,stats)
    baseline=readout(probabilities(initial,torch.full_like(a,-30)).cpu().numpy())
    runs=[];steps=int(config.get('steps',10000));every=int(config.get('log_every',1000))
    for cost_mode in config.get('cost_modes',['uniform','degree_mix']):
      if cost_mode not in ('uniform','degree_mix'):raise ValueError('Unknown cost mode')
      weights=torch.ones_like(a) if cost_mode=='uniform' else .5+.5*degree/degree.mean().clamp_min(1e-12)
      for penalty in config.get('broken_penalties',[.1,1.]):
       for entropy_max in config.get('entropy_weights',[0.,.01]):
        name=f'{cost_mode}_b{penalty:g}_e{entropy_max:g}'
        h=torch.nn.Parameter(initial.clone());b=torch.nn.Parameter(torch.full_like(a,float(np.log(.01/.99))))
        optimizer=torch.optim.Adam([h,b],lr=config.get('lr',.05));history=[]
        torch.cuda.synchronize();started=time.monotonic()
        for step in range(steps+1):
            ramp=min(1.,max(0.,(step/steps-.5)/.3));entropy_weight=entropy_max*ramp
            terms=losses(h,b,a,i,j,r,weights*penalty,config.get('prior_weight',.001),entropy_weight)
            if step%every==0 or step==steps:
                torch.cuda.synchronize()
                record=dict(step=step,seconds=time.monotonic()-started,loss=float(terms[0].detach()),entropy_weight=entropy_weight,
                            **readout(probabilities(h,b).detach().cpu().numpy()))
                if not np.isfinite(record['loss']):raise RuntimeError('Nonfinite H/V loss')
                history.append(record);atomic_write(root/f'history_{name}.json',history,durable=False)
                print('H/V '+name+' '+json.dumps(record),flush=True)
            if step==steps:break
            optimizer.zero_grad(set_to_none=True);terms[0].backward();optimizer.step()
        p=probabilities(h,b).detach().cpu().numpy()
        full=np.zeros((len(d['ids']),3),np.float32);full[:,2]=1;full[d['active']]=p
        labels=np.argmax(full,axis=1).astype(np.uint8)
        np.savez(root/f'solution_{name}.npz',ids=d['ids'],probabilities=full,labels=labels,
                 inherited_broken=d['inherited'],hv_logit=h.detach().cpu().numpy(),broken_logit=b.detach().cpu().numpy(),active=d['active'])
        if config.get('write_result_store',True):
            write_results(root/f'solution_{name}.vcobj',[config['database']], 'classification', 'adam',
                {'fibers':[dict(fiber_uuid=str(fid),family=int(label),enabled=int(label!=2),
                                p_h=float(p[0]),p_v=float(p[1]),p_broken=float(p[2]))
                           for fid,label,p in zip(d['ids'],labels,full)]},
                settings=dict(broken_penalty=float(penalty),entropy_weight=float(entropy_max),steps=steps))
        runs.append(dict(name=name,cost_mode=cost_mode,penalty=penalty,entropy_max=entropy_max,final=history[-1]))
    summary=dict(config=config,input=stats,baseline=baseline,runs=runs,gpu=torch.cuda.get_device_name(),
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(),labels=['H','V','broken'],
                 interpretation='Model relation consistency, not verified family-switch detection; fixed stage1 exclusions')
    atomic_write(root/'summary.json',summary,durable=False)


def run(config):
    prepare(config)
    return launch_tensor_solve(config,__name__,Path(__file__))


def report(config):
    """Audit all saved hard assignments against immutable stage2 inputs."""
    root=Path(config['output_root']);summary=json.loads((root/'summary.json').read_text())
    verified_source=verify_feature_source(summary['config']['database'],json.loads(Path(summary['config']['features']).read_text()))
    with np.load(summary['config']['tensor_cache']) as d:
        rows=[]
        for run in summary['runs']:
            with np.load(root/f"solution_{run['name']}.npz") as s:
                assert np.array_equal(s['ids'],d['ids'])
                assert np.array_equal(s['inherited_broken'],d['inherited'])
                assert np.all(s['labels'][d['inherited']]==2)
                np.testing.assert_allclose(s['probabilities'][d['inherited']],np.tile([0,0,1],(int(d['inherited'].sum()),1)))
                np.testing.assert_allclose(s['probabilities'].sum(1),1,atol=2e-7)
                assert np.array_equal(s['labels'],s['probabilities'].argmax(1))
                label=s['labels'][d['active']];i=d['i'];j=d['j'];r=d['relation']
                kept=(label[i]!=2)&(label[j]!=2)
                violation=((label[i]==label[j])!=(r>0))&kept
                final=run['final'];assert int(violation.sum())==final['all']['violations']
                assert int(kept.sum())==final['all']['retained']
                assert int((label==2).sum())==final['newly_broken']
                rows.append(dict(name=run['name'],**final))
    lines=['# H/V stage2 results','',
        'Whole original fibers; stage1 penalty0.1 exclusions fixed. V=axial, H=perpendicular to the umbilicus axis.',
        'Constraint consistency is not anatomical ground truth or proof of a family-switching fiber.',
        'New broken % uses stage1-retained fibers; total broken % uses all original fibers. Event/arc retention uses stage1-retained input.',
        'Entropy is minimized late; hard readout is argmax(H,V,broken). Shared managed GPU timings are not isolated benchmarks.','',
        '| Cost / penalty / entropy | New broken | Total broken | Retained arc | Retained events | Parallel errors | Perpendicular errors | All errors | Ambiguous | Seconds |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def percent(x):return '—' if x is None else f'{x:.4f}%'
    b=summary['baseline']
    for name,m in [('Axis-only baseline',b)]+[(r['name'],r) for r in rows]:
        vals=[m['newly_broken_percent'],m['total_broken_percent'],m['retained_arc_percent'],m['all']['retained_percent'],
              m['parallel']['violation_percent'],m['perpendicular']['violation_percent'],m['all']['violation_percent'],m['ambiguous_percent']]
        lines.append('|'+name+'|'+'|'.join(map(percent,vals))+'|'+(f"{m['seconds']:.2f}" if 'seconds' in m else '—')+'|')
    lines+=['',f"Inherited broken: {summary['input']['inherited_broken']:,}; active fibers: {summary['input']['active_fibers']:,}; active events: {summary['input']['active_events']:,}.",
            f"GPU: {summary['gpu']}; peak tensor allocation: {summary['peak_allocated_bytes']/1024**2:.1f}MiB.",
            '', 'Saved ternary arrays were audited against input IDs, frozen exclusions and independently recomputed retained/violated events.']
    destination=Path(config['report']);destination.write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)
    return dict(report=str(destination),verified_runs=len(rows),verified_source=verified_source)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--unmanaged',action='store_true');parser.add_argument('--devices')
    args=parser.parse_args()
    if not args.unmanaged:
        config = json.loads(args.config.read_text())
        if args.devices:
            config['devices'] = args.devices
        run(config)
        raise SystemExit(0)
    solve(json.loads(args.config.read_text()))
