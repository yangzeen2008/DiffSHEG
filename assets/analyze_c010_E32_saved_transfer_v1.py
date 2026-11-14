"""CPU-only description of the completed E32 artifacts. No model or optimizer."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require

RUN = ROOT / 'logs/c010_E32_authorized_single_20261026T060759Z'
OUT = ROOT / 'logs/c010_E32_saved_transfer_CPU_20261026'
NAMES = ('layers.0.weight', 'layers.0.bias', 'layers.2.weight', 'layers.2.bias')
SIZES = (32768, 64, 1536, 24)


def read(path):
    path = Path(path)
    require(path.stat().st_size < 8 << 20, 'Bounded saved metadata')
    return json.loads(path.read_text(encoding='utf8'))


def freeze():
    w = read(RUN / 'learning_actual/worker_result_v1.json')
    q = read(RUN / 'quality_actual/completion_v1.json')
    p = read(RUN / 'enabled_quality_protocol_v2.json')
    index = read(RUN / 'quality_actual/capture_index_v1.json')
    require(w['failure'] is None and w['updates'] == 32 and q['resources_closed'], 'Completed new E32 support')
    paths = [RUN / n for n in ('actual_result_summary_v1.json', 'enabled_quality_protocol_v2.json',
             'learning_actual/worker_result_v1.json', 'learning_actual/completion_v1.json',
             'quality_actual/completion_v1.json', 'quality_actual/capture_index_v1.json',
             'quality_actual/strength_v1.json', 'quality_actual/paired_metrics_v1.json')]
    paths += [Path(__file__), ROOT / 'assets/analyze_c010_C32_residual_transfer_v1.py',
              ROOT / 'assets/analyze_v5_physical_motion_spectrum.py', ROOT / 'datasets/beat_bvh_layout.py',
              ROOT / 'paper-workbench/records/2026-10-25-c010-c32-residual-transfer.md']
    bindings = [file_binding(x) for x in paths]
    bindings += [x['binding'] for x in w['snapshots'] + w['gradient_traces']]
    bindings += [x['arrays_binding'] for x in index['cases']] + list(p['stats'].values())
    require(len(w['snapshots']) == 33 and len(w['gradient_traces']) == 32 and len(index['cases']) == 16, 'All new saved support')
    for b in bindings:
        require(file_binding(b['path']) == b, 'Freeze exact saved bytes')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT / 'frozen_plan_v1.json', dict(inputs=bindings, snapshots=w['snapshots'],
        gradients=w['gradient_traces'], cases=index['cases'], stats=p['stats'], arm_coordinates=p['arm_coordinates'],
        CPU_seconds=180, RSS_bytes=2 << 30, output_bytes=32 << 20, segments=[[0,30],[30,40],[40,50],[50,60]],
        scope='New E32 only; no C32 rerun, FFT, hidden-feature probe, model call, AD, optimizer, target or training.',
        physical_definition='Reuse original SO3 local velocity and two differences at15fps; no parallel transport.',
        inference_stage_residuals_archived=False, inference_hidden_features_archived=False,
        no_causal_attribution_from_endpoint_projections=True, queued_actions=[]))
    print('FROZEN_NEW_E32_SAVED_ARTIFACTS_ONLY')


def analyze():
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    start = time.monotonic()
    import numpy as np
    import psutil
    import torch
    from scipy.spatial.transform import Rotation
    from assets.analyze_c010_C32_residual_transfer_v1 import old_math
    p = read(OUT / 'frozen_plan_v1.json')
    proc = psutil.Process()
    peak = 0
    def check():
        nonlocal peak
        peak = max(peak, proc.memory_info().rss)
        require(time.monotonic()-start < p['CPU_seconds'] and peak < p['RSS_bytes'] and not (OUT/'STOP').exists(), 'CPU saved analysis bounds')
    def unchanged():
        for b in p['inputs']:
            check(); require(file_binding(b['path']) == b, 'Saved inputs unchanged')
    unchanged()
    require(not torch.cuda.is_initialized(), 'CPU tensors only')
    norm = lambda x: float(np.linalg.norm(x.ravel()))
    def vector(h):
        return np.concatenate([h[n].detach().numpy().astype(np.float64).ravel() for n in NAMES])
    heads = []
    for s in p['snapshots']:
        check(); v = torch.load(s['binding']['path'], map_location='cpu', weights_only=True)
        require(v['step'] == s['step'], 'Saved snapshot step')
        heads.append(vector(v['head']))
    heads = np.stack(heads); steps = np.diff(heads, axis=0)
    grads = []
    for g in p['gradients']:
        check(); v = torch.load(g['binding']['path'], map_location='cpu', weights_only=True)
        require(v['step'] == g['step'], 'Saved gradient step')
        grads.append(np.concatenate([x.numpy().astype(np.float64).ravel() for x in v['gradients']]))
    grads = np.stack(grads)
    require(heads.shape == (33,34392) and steps.shape == grads.shape == (32,34392)
            and np.isfinite(heads).all() and np.isfinite(grads).all(), 'Complete finite saved arrays')
    derived = dict(heads=heads, step_deltas=steps, gradients=grads)
    row = []
    for i, (g, u) in enumerate(zip(grads, steps)):
        gn, un = norm(g), norm(u); dot = float(np.dot(g,u))
        row.append(dict(step=i+1, source_index=i%4, gradient_L2=gn, delta_L2=un,
            clip_scale=min(1., .5/(gn+1e-6)), gradient_dot_actual_delta=dot,
            cosine_actual_delta_to_negative_gradient=None if gn*un==0 else -dot/(gn*un)))
    def path(values):
        length = float(sum(norm(x) for x in values)); net = norm(values.sum(axis=0))
        return dict(path_L2=length, net_L2=net, net_over_path=None if length==0 else net/length)
    blocks = []; offset = 0
    for name, size in zip(NAMES,SIZES):
        ids = slice(offset,offset+size); g = grads[:,ids]; u = steps[:,ids]
        blocks.append(dict(name=name, **path(u), initial_L2=norm(heads[0,ids]),
            final_L2=norm(heads[-1,ids]), max_absolute_net_delta=float(np.max(np.abs(heads[-1,ids]-heads[0,ids]))),
            saved_gradient_energy=float(np.sum(g*g)), gradient_delta_dot=float(np.sum(g*u))))
        offset += size
    def cosine(a,b):
        z=norm(a)*norm(b); return None if z==0 else float(np.dot(a,b)/z)
    alignment=dict(adjacent_gradient_cosines=[cosine(grads[i-1],grads[i]) for i in range(1,32)],
        same_source_four_step_gradient_cosines=[cosine(grads[i-4],grads[i]) for i in range(4,32)])
    arm=p['arm_coordinates']; joints=[i//3 for i in arm[::3]]
    tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf8'))
    names=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    groups={side:[i for i,j in enumerate(joints) if names[j].startswith(prefix)]
            for side,prefix in [('left_arm','L'),('right_arm','R')]}
    mean=np.load(p['stats']['aa_mean']['path'],allow_pickle=False).astype(np.float64)
    std=np.maximum(np.load(p['stats']['aa_std']['path'],allow_pickle=False).astype(np.float64),.01)
    physical=old_math(np,Rotation)
    def jerk(x):
        r=physical['axis_angle_rotations'](x[:,:141],mean,std)
        return np.diff(physical['velocity'](r)[:,joints]*math.pi/180*15,n=2,axis=0)*15**2
    mask=np.array([not any(t-3<s<=t for s in (30,40,50)) for t in range(3,60)])
    def projection(x):
        dc=x.mean(axis=0); total=float(np.mean(x*x)); constant=float(np.mean(dc*dc))
        variable=float(np.mean((x-dc)**2))
        require(abs(total-constant-variable)<1e-15,'Orthogonal temporal projection')
        return dict(total_energy=total, constant_energy=constant, variable_energy=variable,
                    constant_fraction=None if total==0 else constant/total)
    def energy(x): return float(np.mean(np.sum(x*x,axis=-1)))
    strength=read(RUN/'quality_actual/strength_v1.json')
    cases=[]; parity=[]
    for i,m in enumerate(p['cases']):
        check()
        with np.load(m['arrays_binding']['path'],allow_pickle=False) as z:
            a=z['reference_committed'][0].astype(np.float64); b=z['candidate_committed'][0].astype(np.float64)
        require(a.shape==b.shape==(60,192),'Complete new saved trajectories')
        d=b[:,arm]-a[:,arm]; ja,jb=jerk(a),jerk(b)
        derived[f'case{i}_delta']=d;derived[f'case{i}_reference_jerk']=ja;derived[f'case{i}_candidate_jerk']=jb
        sides={}
        for side,ids in groups.items():
            x,y=ja[mask][:,ids],jb[mask][:,ids]; delta=y-x
            ea,eb,ed=energy(x),energy(y),energy(delta);cross=2*float(np.mean(np.sum(x*delta,axis=-1)))
            require(abs(eb-ea-cross-ed)<1e-8,'Jerk energy identity')
            for key,value in [('E9_energy',ea),('E32_energy',eb),('correction_energy',ed)]:
                accepted=strength['cases'][i]['arms'][side][key]
                error=abs(value-accepted)/max(1.,abs(accepted));parity.append(error)
                require(error<1e-9,'Parity with completed quality, no new score')
            sides[side]=dict(E9_energy=ea,E32_energy=eb,correction_energy=ed,cross_term=cross)
        cases.append(dict(identity=m['identity'],full_projection=projection(d),
            segment_projections=[dict(frames=[a,b],**projection(d[a:b])) for a,b in p['segments']],jerk=sides))
    pooled={}
    for side in groups:
        v={k:float(np.mean([c['jerk'][side][k] for c in cases])) for k in ('E9_energy','E32_energy','correction_energy','cross_term')}
        e,ed=v['E9_energy'],v['correction_energy'];rho=math.sqrt(ed/e)
        v.update(rho=rho,cosine=v['cross_term']/(2*math.sqrt(e*ed)),
            RMS_change_percent=100*(math.sqrt(v['E32_energy']/e)-1),
            best_possible_RMS_reduction_percent_at_saved_correction_norm=100*rho,
            cases_energy_increased=sum(c['jerk'][side]['E32_energy']>c['jerk'][side]['E9_energy'] for c in cases))
        pooled[side]=v
    fractions=[c['full_projection']['constant_fraction'] for c in cases]
    segments=[x['constant_fraction'] for c in cases for x in c['segment_projections']]
    def stats(x):return dict(minimum=float(min(x)),median=float(np.median(x)),maximum=float(max(x)),count=len(x))
    with (OUT/'derived_saved_vectors_v1.npz').open('xb') as f:np.savez_compressed(f,**derived)
    result=dict(status='NEW_E32_SAVED_TRANSFER_DESCRIPTION_NOT_CAUSAL',optimizer=dict(steps=row,whole_path=path(steps),
        clipped_steps=sum(x['clip_scale']<1 for x in row),all_steps_negative_gradient_dot_delta=all(x['gradient_dot_actual_delta']<0 for x in row),
        blocks=blocks,alignment=alignment),cases=cases,offset_summary=dict(full=stats(fractions),segments=stats(segments)),
        aggregate_interior_jerk=pooled,physical_parity_max_relative_error=max(parity),
        inference_stage_residuals_archived=False,inference_hidden_features_archived=False,
        cannot_separate_instantaneous_head_output_from_ODE_transfer=True,
        derived_binding=file_binding(OUT/'derived_saved_vectors_v1.npz'),CPU_seconds=time.monotonic()-start,
        peak_RSS_bytes=peak,new_model_calls=0,new_AD=0,new_updates=0,new_optimizer_instances=0,
        new_sampling=0,target_payload_reads=0,CUDA_initialized=torch.cuda.is_initialized(),quality_gate_changed=False,queued_actions=[])
    unchanged();check();require(not torch.cuda.is_initialized(),'No CUDA analysis')
    require(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file())<p['output_bytes'],'Bounded diagnostic outputs')
    bounded_json(OUT/'analysis_result_v1.json',result)
    print(json.dumps({k:result[k] for k in ['status','offset_summary','aggregate_interior_jerk','CPU_seconds','peak_RSS_bytes']},ensure_ascii=False))
    print(json.dumps(dict(clipped_steps=result['optimizer']['clipped_steps'],path=result['optimizer']['whole_path'],all_descent=result['optimizer']['all_steps_negative_gradient_dot_delta'])))


def readback():
    """Alternative scalar fsum of saved vectors; no Torch, geometry or sampler."""
    start=time.monotonic()
    import numpy as np
    p=read(OUT/'frozen_plan_v1.json');r=read(OUT/'analysis_result_v1.json')
    require(file_binding(r['derived_binding']['path'])==r['derived_binding'],'Saved derived bytes')
    checked=0;largest=0.
    def equal(a,b):
        nonlocal checked,largest
        checked+=1;err=abs(a-b)/max(1.,abs(b));largest=max(largest,err)
        require(err<1e-10,'Independent scalar description readback')
    with np.load(r['derived_binding']['path'],allow_pickle=False) as z:
        g=z['gradients'];u=z['step_deltas'];h=z['heads']
        for i,row in enumerate(r['optimizer']['steps']):
            equal(math.sqrt(math.fsum(float(x)*float(x) for x in g[i])),row['gradient_L2'])
            equal(math.sqrt(math.fsum(float(x)*float(x) for x in u[i])),row['delta_L2'])
            equal(math.fsum(float(a)*float(b) for a,b in zip(g[i],u[i])),row['gradient_dot_actual_delta'])
        equal(math.sqrt(math.fsum((float(b)-float(a))**2 for a,b in zip(h[0],h[-1]))),r['optimizer']['whole_path']['net_L2'])
        for i,c in enumerate(r['cases']):
            d=z[f'case{i}_delta'].tolist()
            for field,values in [(c['full_projection'],d)]+[(v,d[v['frames'][0]:v['frames'][1]]) for v in c['segment_projections']]:
                means=[math.fsum(x[j] for x in values)/len(values) for j in range(24)]
                equal(math.fsum(x*x for row in values for x in row)/(len(values)*24),field['total_energy'])
                equal(math.fsum(x*x for x in means)/24,field['constant_energy'])
    for b in p['inputs']:require(file_binding(b['path'])==b,'Frozen sources retained after scalar readback')
    require(time.monotonic()-start<90,'Bounded scalar readback')
    bounded_json(OUT/'scalar_readback_v1.json',dict(status='NEW_E32_SAVED_SCALARS_READBACK_PASS',checked=checked,
        maximum_relative_or_unit_absolute_difference=largest,CPU_seconds=time.monotonic()-start,
        independently_recomputed_SO3=False,new_model_calls=0,new_AD=0,new_updates=0,new_optimizer_instances=0,
        target_payload_reads=0,analysis_binding=file_binding(OUT/'analysis_result_v1.json')))
    print(json.dumps(dict(status='SCALAR_READBACK_PASS',checked=checked,largest=largest)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    for name in ['freeze','analyze','readback']:mode.add_argument('--'+name,action='store_true')
    a=parser.parse_args()
    if a.freeze:freeze()
    elif a.analyze:analyze()
    else:readback()
