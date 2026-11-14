# -*- coding: utf-8 -*-
"""Prepare original eight directions as exact float64 seeds for bounded review."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e274_real_rk4_float64_delta_v1 as p


def main():
    source=p.snapshot('assets/design_e274_float64_combination_v1.py');protocol=p.load('protocol_v1.json')
    old_protocol=json.loads((ROOT/'logs/e270_real_rk4_cotangent_20261014_r2/protocol_v1.json').read_bytes())
    old_result=json.loads((ROOT/'logs/e270_real_rk4_cotangent_20261014_r2/worker_cold_result.json').read_bytes())
    original=p.snapshot(old_result['artifact_binding']['path']);p.require(original['binding']==old_result['artifact_binding'],'Frozen original direction package')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    p.require('torch' not in sys.modules,'CPU-only preparation')
    names=old_protocol['components'];p.require(names==protocol['components'] and old_protocol['coefficient']==protocol['coefficient']==.125,'Original order/engineering coefficient')
    with np.load(ROOT/original['binding']['path'],allow_pickle=False) as z:seeds={n:z[n].copy() for n in names};old_joint=z['joint_seed'].copy()
    p.require(all(v.dtype==np.float32 and v.shape==(1,30,192) and np.isfinite(v).all() for v in seeds.values()),'Every original all-coordinate component direction')
    promoted={n:v.astype(np.float64) for n,v in seeds.items()};p.require(all(np.array_equal(v.astype(np.float32),seeds[n]) for n,v in promoted.items()),'Lossless exact value promotion')
    joint=promoted[names[0]].copy()*.125
    for name in names[1:]:joint+=promoted[name]*.125
    p.require(joint.dtype==np.float64 and np.isfinite(joint).all(),'Actual fixed-order float64 joint seed')
    promoted['joint']=joint
    with (p.OUT/'next_float64_component_seeds_v1.npz').open('xb') as f:np.savez_compressed(f,**promoted)
    p.verify(source);p.verify(original)
    plan=dict(status='PROPOSED_REAL_RK4_50_FLOAT64_WEIGHTED_EIGHT_DIRECTION_VJP',source_binding=source['binding'],parent_binding=p.snapshot(p.NS+'/author_review_v1.json')['binding'],
        original_float32_component_package_binding=original['binding'],float64_seed_package_binding=p.snapshot(p.NS+'/next_float64_component_seeds_v1.npz')['binding'],
        material_bindings=[x['binding'] for x in protocol['materials'] if x['role'] in ('config','checkpoint','bank','cotangents')],first_point_reference_binding=next(x['binding'] for x in protocol['materials'] if x['role']=='point_reference'),
        implementation_reference_binding=p.snapshot('assets/probe_e274_real_rk4_float64_delta_v1.py')['binding'],components=names,coefficient=.125,
        recipe='Original saved float32 component values cast losslessly64; first30 naturalframes/all192. Joint fixed-order CPUfloat64 alpha-add; each individual seed unweighted; parameter reference same order CPUfloat64 alpha-add.',
        max_joint_seed_difference_from_original_float32_sum=float(np.abs(joint-old_joint.astype(np.float64)).max()),
        sampler='Same original RK4/50 cold34 window, exact originalfloat32 noises/timegrid, realfloat64 E9 velocity/constant-feature adapters supported by E274',
        VJP_order=['joint']+names,proposed_parameter_VJPs=9,proposed_field_calls=2200,proposed_owner_seconds=600,proposed_worker_seconds=360,proposed_RSS_bytes=6<<30,proposed_CUDA_allocator_bytes=6<<30,proposed_export_bytes=32<<20,
        budget_review_required='Measured one replay23.3-23.6s; nineabout211s plus22s sampling, loading/hash/CPU accumulation/comparisons; original6GiB caps retain two CPUfloat64 maps, streamcurrent VJP.',
        output_parity_required=True,all_original_noise_time_replay_checks_required=True,fixed8_raw_samples_per_parameter=True,raw_component_samples_required=True,
        implemented=False,execution_ready=False,original_gradient_atol=1e-6,original_gradient_rtol=1e-4,no_tolerance_or_weight_selection=True,no_training_precision_change=True,
        fixed_saved_cotangent_not_live_loss=True,single_cold_window_only=True,original_full_four_window_gate='0/2 unchanged',optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED',independent_review=False)
    p.save('next_float64_weighted_combination_design_v1.json',plan);print(json.dumps(dict(status=plan['status'],VJPs=9,fields=2200)))


if __name__=='__main__':main()
