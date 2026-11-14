"""Offline ES cotangent diagnostics on exactly two saved real endpoints.

No models, sampler, checkpoints, model VJP, optimizer, projection or new recipe.
Directions live in the same normalized192D endpoint coordinates as the prior
real small-head VJP; physical diagnostics retain existing rotation conventions.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import math
import os
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
SOURCE=ROOT/'logs/c010_conditional_endpoint_real_pair_20261025'
OUT=ROOT/'logs/c010_real_pair_endpoint_directions_20261025/corrected_v2'
DT=1/15
FD_STEP=1e-5
FD_ATOL=1e-6
FD_RTOL=1e-5
DIRECTIONS=('full_ES','attraction_only','repulsion_contribution')


def read(path):return json.loads(Path(path).read_text('utf8'))


def binding(path):
    path=Path(path);raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def check(item):
    now=binding(item['path'])
    if any(now[k]!=item[k] for k in ('bytes','sha256')):
        raise ValueError('Changed input: '+item['path'])


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    began=time.monotonic();OUT.mkdir(exist_ok=False)
    protocol=read(SOURCE/'frozen_protocol_v1.json');handoff=read(SOURCE/'final_handoff_v1.json')
    assert handoff['actual_field_calls']==4800 and handoff['optimizer_updates']==0 and handoff['resources_closed']
    protected={a['path']:a for a in handoff['artifacts']}
    inputs=[binding(Path(__file__)),binding(SOURCE/'final_handoff_v1.json'),binding(SOURCE/'frozen_protocol_v1.json'),
            protected[str(SOURCE/'pair_endpoints_v1.npz')],protected[str(SOURCE/'real_pair_measurement_v1.json')],
            protocol['label_binding'],binding(ROOT/'utils/c010_conditional_energy_score.py'),
            binding(ROOT/'utils/c010_conditional_endpoint_pair.py'),binding(ROOT/'datasets/rotation_converter.py'),
            binding(ROOT/'datasets/beat_bvh_layout.py')]
    plan=dict(status='FROZEN_SAVED_PAIR_COTANGENT_DIAGNOSTIC',input_bindings=inputs,
        prior_attempt='Parent retains original source, frozen plan, uncompressed cotangents and output-budget failure; only lossless storage compression changes',
        source_identity=protocol['source_identity'],pair_seed=protocol['pair_seed'],
        scope='Exactly two already generated zero-head E9 endpoints and their one existing label; no other source/seed',
        coordinates='Original normalized192D outputs; only24 arm coordinates have ES cotangents',
        directions=dict(full_ES='-grad ES',attraction_only='-grad attraction',repulsion_contribution='+grad repulsion'),
        common_direction_scale='All three divided by RMS of full_ES descent over the2x60x8 normalized3D arm vectors; decomposition preserved',
        physical_conversion='Original AA mean/std floor0.01 and original SO3 converter, not normalized-coordinate amplitude',
        metrics=dict(pose='physical geodesic pose RMS, each arm/draw full60,first30,later30',
            own_jerk='preceding-body local angular differences, RMS; exclude stencils crossing true seams30,40,50',
            GT_jerk_error='same supported jerk RMS error relative to unique paired GT',
            amplitude='All ordered/self-inclusive SO3 pairwise angle RMS, each arm/draw full60 and six fixed10-frame blocks; absolute GT error and signed gap'),
        expected_metric_rows=64,directional_metric_checks=192,dt_seconds=DT,
        finite_difference=dict(symmetric_step=FD_STEP,atol=FD_ATOL,rtol=FD_RTOL,
            no_step_search=True,coordinate_units='normalized endpoint units, not radians'),
        derivative_sign_tolerance='1e-8+1e-7*abs(metric_value); both AD and finite difference must support sign',
        absolute_amplitude_kink_tolerance_radians=1e-9,
        branch_cut_stop_margin_radians=1e-4,
        working_precision='CPUfloat64 endpoint math only; reproduce prior float32 objective and endpoint gradient norms within1e-6',
        interpretation='Any robust positive full_ES metric slope is a local endpoint conflict, not a formal quality gate or parameter-update result',
        limits=dict(seconds=180,RSS_bytes=2<<30,output_bytes=8<<20),
        no_model_loading=True,no_model_VJP=True,no_new_sampling=True,no_optimizer_or_parameter_updates=True,
        no_gradient_projection=True,no_new_weights_or_recipe=True,old_quality_gates_preserved=True)
    save('frozen_plan_v1.json',plan)
    for item in inputs:check(item)
    import numpy as np
    import psutil
    import torch
    from utils.c010_conditional_energy_score import conditional_energy_score,ConditionalPairDeclaration
    from utils.c010_conditional_endpoint_pair import physical_arm_rotations
    torch.set_num_threads(2)
    peak=0
    def budget():
        nonlocal peak
        info=psutil.Process().memory_info();peak=max(peak,info.rss,getattr(info,'peak_wset',0))
        if time.monotonic()-began>180 or peak>2<<30:raise RuntimeError('Offline endpoint CPU time/RSS limit')
    spec=importlib.util.spec_from_file_location('_c010_direction_rotation_leaf',ROOT/'datasets/rotation_converter.py')
    rot=importlib.util.module_from_spec(spec);spec.loader.exec_module(rot)
    labels=read(protocol['label_binding']['path'])
    assert labels['identity']==protocol['label_identity']
    with np.load(SOURCE/'pair_endpoints_v1.npz',allow_pickle=False) as saved:
        arrays=[saved['candidate_'+str(i)].copy() for i in (1,2)]
    observed=read(SOURCE/'real_pair_measurement_v1.json')
    declaration=ConditionalPairDeclaration(('saved_fixed_condition',)*3,('draw1','draw2'))
    def tensors(dtype):
        x=tuple(torch.tensor(a,dtype=dtype,requires_grad=True) for a in arrays)
        y=torch.tensor(labels['target'],dtype=dtype)[None]
        mean=torch.tensor(labels['statistics']['aa_mean'],dtype=dtype)
        std=torch.tensor(labels['statistics']['aa_std'],dtype=dtype)
        return x,y,mean,std
    # New offline readback, not a rerun of any model/assembly verification.
    x32,y32,mean32,std32=tensors(torch.float32)
    t32=conditional_energy_score(*(physical_arm_rotations(x,mean32,std32) for x in x32),
        physical_arm_rotations(y32,mean32,std32),declaration=declaration)
    g32=torch.autograd.grad(t32.score,x32)
    readback=dict(loss=float(t32.score),endpoint_norms=[float(g.double().norm()) for g in g32])
    assert abs(readback['loss']-observed['loss'])<1e-6
    assert all(abs(a-b)<1e-6 for a,b in zip(readback['endpoint_norms'],observed['endpoint_derivative_norms']))
    del x32,y32,t32,g32
    x,y,mean,std=tensors(torch.float64)
    base=tuple(physical_arm_rotations(v,mean,std) for v in x)
    truth=physical_arm_rotations(y,mean,std)
    terms=conditional_energy_score(*base,truth,declaration=declaration)
    gradients={}
    for name,value in (('full_ES',terms.score),('attraction_only',terms.attraction),('repulsion_contribution',terms.repulsion)):
        gradients[name]=tuple(g.detach() for g in torch.autograd.grad(value,x,retain_graph=True))
    arm=torch.tensor([3*j+k for j in (3,4,5,6,25,26,27,28) for k in range(3)])
    protected_dims=[j for j in range(192) if j not in set(arm.tolist())]
    assert all(torch.count_nonzero(g[...,protected_dims])==0 for pair in gradients.values() for g in pair)
    scale=torch.sqrt(torch.cat([g.index_select(-1,arm).reshape(-1,3) for g in gradients['full_ES']]).square().sum(-1).mean())
    assert torch.isfinite(scale) and scale>0
    directions={name:tuple((-g if name!='repulsion_contribution' else g)/scale for g in pair) for name,pair in gradients.items()}
    decomposition=max(float((a-b-c).abs().max()) for a,b,c in zip(directions['full_ES'],directions['attraction_only'],directions['repulsion_contribution']))
    assert decomposition<1e-10
    ends=torch.arange(3,60)
    interior=torch.ones(57,dtype=torch.bool)
    for seam in (30,40,50):interior &= ~((ends-3<seam)&(ends>=seam))
    masks={'interior_all':interior,'first30_interior':interior&(ends<30),'later30_interior':interior&(ends>=30)}
    assert [int(m.sum()) for m in masks.values()]==[48,27,21]
    sides={'left_arm':torch.tensor([4,5,6,7]),'right_arm':torch.tensor([0,1,2,3])}
    ranges={'full':(0,60),'first30':(0,30),'later30':(30,60)}
    spans=[('full',0,60)]+[('block'+str(i//10+1),i,i+10) for i in range(0,60,10)]
    max_angle=0.
    inspect_angles=[True]
    def logarithm(matrix):
        nonlocal max_angle
        value=rot.matrix_to_axis_angle(matrix)
        if inspect_angles[0]:max_angle=max(max_angle,float(value.detach().norm(dim=-1).max()))
        return value
    def amplitude(r):
        return logarithm(r[:,:,None].transpose(-1,-2)@r[:,None,:]).square().sum(-1).mean().sqrt()
    def jerk(r):
        angular=logarithm(r[:,:-1].transpose(-1,-2)@r[:,1:])/DT
        return torch.diff(torch.diff(angular,dim=1)/DT,dim=1)/DT
    with torch.no_grad():
        target_jerk=jerk(truth)
        target_amplitude={(side,start,stop):amplitude(truth[:,start:stop].index_select(2,ids))
                          for side,ids in sides.items() for _,start,stop in spans}
    def metrics(matrices):
        values={};metadata={}
        for draw,r in enumerate(matrices):
            pose=logarithm(r.transpose(-1,-2)@truth)
            j=jerk(r)
            for side,ids in sides.items():
                prefix=f'draw{draw+1}/{side}/'
                for scope,(start,stop) in ranges.items():
                    key=prefix+'pose_RMS/'+scope
                    values[key]=pose[:,start:stop].index_select(2,ids).square().sum(-1).mean().sqrt()
                    metadata[key]=dict(draw=draw+1,arm=side,kind='pose_RMS',scope=scope)
                for scope,mask in masks.items():
                    for kind,v in (('own_jerk_RMS',j),('GT_jerk_error_RMS',j-target_jerk)):
                        key=prefix+kind+'/'+scope
                        values[key]=v[:,mask].index_select(2,ids).square().sum(-1).mean().sqrt()
                        metadata[key]=dict(draw=draw+1,arm=side,kind=kind,scope=scope,stencil_count=int(mask.sum()))
                for scope,start,stop in spans:
                    a=amplitude(r[:,start:stop].index_select(2,ids));g=target_amplitude[side,start,stop]
                    key=prefix+'amplitude_abs_error/'+scope
                    values[key]=(a-g).abs()
                    gap=float((a-g).detach())
                    metadata[key]=dict(draw=draw+1,arm=side,kind='amplitude_abs_error',scope=scope,start=start,stop=stop,
                        prediction_amplitude=float(a.detach()),GT_amplitude=float(g),signed_gap=gap,
                        under_GT=gap<0,at_GT_kink=abs(gap)<=1e-9)
        return values,metadata
    values,metadata=metrics(base)
    assert len(values)==64 and max_angle<math.pi-1e-4,'Fixed local derivative is too near a principal-log branch cut'
    inspect_angles[0]=False
    names=list(values)
    slopes={};metric_grads={};baseline={key:float(value.detach()) for key,value in values.items()}
    for key,value in values.items():
        budget()
        grads=torch.autograd.grad(value,x,retain_graph=True,allow_unused=True)
        grads=tuple(torch.zeros_like(v) if g is None else g.detach() for v,g in zip(x,grads))
        assert all(torch.isfinite(g).all() for g in grads),key
        metric_grads[key]=grads
        slopes[key]={name:float(sum((g*d).sum() for g,d in zip(grads,pair))) for name,pair in directions.items()}
        assert abs(slopes[key]['full_ES']-slopes[key]['attraction_only']-slopes[key]['repulsion_contribution'])<1e-8+1e-10*max(abs(v) for v in slopes[key].values())
    finite={};max_fd_absolute=0.;max_fd_scaled=0.
    for name,direction in directions.items():
        budget()
        with torch.no_grad():
            plus,_=metrics(tuple(physical_arm_rotations(v.detach()+FD_STEP*d,mean,std) for v,d in zip(x,direction)))
            minus,_=metrics(tuple(physical_arm_rotations(v.detach()-FD_STEP*d,mean,std) for v,d in zip(x,direction)))
        finite[name]={key:float((plus[key]-minus[key])/(2*FD_STEP)) for key in names}
        for key in names:
            actual=slopes[key][name];fd=finite[name][key];err=abs(actual-fd)
            tolerance=FD_ATOL+FD_RTOL*max(abs(actual),abs(fd))
            max_fd_absolute=max(max_fd_absolute,err);max_fd_scaled=max(max_fd_scaled,err/tolerance)
            if err>tolerance:raise ValueError('Fixed finite difference failed: '+name+' '+key)
    rows=[]
    def sign(ad,fd,value):
        tol=1e-8+1e-7*abs(value)
        if min(ad,fd)>tol:return 'increase'
        if max(ad,fd)<-tol:return 'decrease'
        if max(abs(ad),abs(fd))<=tol:return 'numerical_zero'
        return 'numerically_unresolved'
    for key in names:
        directions_readout={}
        for name in DIRECTIONS:
            ad=slopes[key][name];fd=finite[name][key]
            directions_readout[name]=dict(AD_slope=ad,finite_difference_slope=fd,
                sign=sign(ad,fd,baseline[key]),relative_slope=ad/baseline[key] if baseline[key]!=0 else None)
            if metadata[key]['kind']=='amplitude_abs_error' and not metadata[key]['at_GT_kink']:
                directions_readout[name]['amplitude_slope']=ad*(1 if metadata[key]['signed_gap']>0 else -1)
        rows.append(dict(key=key,value=baseline[key],**metadata[key],directions=directions_readout))
    summaries={}
    for kind in ('pose_RMS','own_jerk_RMS','GT_jerk_error_RMS','amplitude_abs_error'):
        part=[r for r in rows if r['kind']==kind]
        summaries[kind]=dict(rows=len(part),by_direction={name:{s:sum(r['directions'][name]['sign']==s for r in part)
            for s in ('increase','decrease','numerical_zero','numerically_unresolved')} for name in DIRECTIONS},
            attraction_decrease_but_full_increase=sum(r['directions']['attraction_only']['sign']=='decrease' and r['directions']['full_ES']['sign']=='increase' for r in part))
    conflicts=[r['key'] for r in rows if r['directions']['full_ES']['sign']=='increase']
    under_shrink=[r['key'] for r in rows if r['kind']=='amplitude_abs_error' and r['under_GT'] and r['directions']['full_ES']['sign']=='increase']
    full_amp=[r for r in rows if r['kind']=='amplitude_abs_error' and r['scope']=='full']
    full_jerk=[r for r in rows if r['kind']=='own_jerk_RMS' and r['scope']=='interior_all']
    arrays={f'direction_{name}_{i+1}':v.numpy() for name,pair in directions.items() for i,v in enumerate(pair)}
    arrays.update({f'metric_gradient_{k:03}_{i+1}':v.numpy() for k,key in enumerate(names) for i,v in enumerate(metric_grads[key])})
    with (OUT/'endpoint_directions_and_metric_gradients_v1.npz').open('xb') as stream:np.savez_compressed(stream,**arrays)
    direction_rms={name:float(torch.cat([v.index_select(-1,arm).reshape(-1,3) for v in pair]).square().sum(-1).mean().sqrt()) for name,pair in directions.items()}
    objective_slopes={name:float(sum((g*d).sum() for g,d in zip(gradients['full_ES'],pair))) for name,pair in directions.items()}
    assert objective_slopes['full_ES']<0
    assert not torch.cuda.is_initialized()
    assert not any(n.split('.')[0] in ('models','trainers','runner','datasets') for n in sys.modules)
    budget()
    for item in inputs:check(item)
    size=sum(p.stat().st_size for p in OUT.iterdir() if p.is_file());assert size<8<<20
    result=dict(status='ENDPOINT_LOCAL_CONFLICT_FOUND_NOT_PARAMETER_UPDATE_PROOF' if conflicts else 'NO_LOCAL_CONFLICT_ON_FIXED_PAIR_NOT_QUALITY_PASS',
        source_identity=protocol['source_identity'],pair_seed=protocol['pair_seed'],metric_rows=64,directional_metric_checks=192,
        summary=summaries,full_amplitude_rows=full_amp,full_interior_jerk_rows=full_jerk,
        full_ES_conflict_metric_keys=conflicts,under_GT_and_full_ES_shrinks_amplitude=under_shrink,
        float32_real_worker_readback=readback,float64_endpoint_loss=float(terms.score.detach()),
        common_normalized_coordinate_RMS_scale=float(scale),direction_arm_vector_RMS=direction_rms,
        maximum_direction_decomposition_error=decomposition,ES_directional_slopes=objective_slopes,
        maximum_baseline_or_target_log_angle=max_angle,minimum_pi_margin=math.pi-max_angle,
        maximum_finite_difference_absolute_error=max_fd_absolute,maximum_finite_difference_tolerance_fraction=max_fd_scaled,
        rows=rows,only_saved_endpoint_autodiff=True,new_model_calls=0,new_model_VJPs=0,
        new_generated_motion=0,finite_difference_endpoint_perturbations=6,optimizer_updates=0,
        new_quality_gate_decision=False,old_gate_status_preserved='REGRESSION_STOP',
        training_admission=False,parameter_update_improvement_proven=False,new_recipe_selected=False,
        CUDA_initialized=False,peak_RSS_bytes=peak,wall_seconds=time.monotonic()-began,queued_actions=[])
    save('directional_result_v1.json',result)
    print(json.dumps({k:result[k] for k in ('status','summary','common_normalized_coordinate_RMS_scale','direction_arm_vector_RMS','ES_directional_slopes','minimum_pi_margin','maximum_finite_difference_absolute_error','maximum_finite_difference_tolerance_fraction','wall_seconds','peak_RSS_bytes')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
