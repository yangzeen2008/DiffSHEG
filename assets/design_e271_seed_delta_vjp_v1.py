# -*- coding: utf-8 -*-
"""Publish exact full-shape seed delta for a proposed three-VJP control."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e271_real_rk4_precision_control_v1 as p


def main():
    source=p.snapshot('assets/design_e271_seed_delta_vjp_v1.py')
    r=p.load('worker_cold_result.json');a=p.load('author_review_v1.json');protocol=p.load('protocol_v1.json')
    row=p.snapshot(r['artifact_binding']['path']);p.require(row['binding']==r['artifact_binding'],'Frozen real seed arrays')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    p.require('torch' not in sys.modules,'CPU-only design preparation')
    with np.load(ROOT/row['binding']['path'],allow_pickle=False) as z:
        baseline=z['joint_seed'].copy();control=z['control_seed'].copy()
    exact=control.astype(np.float64)-baseline.astype(np.float64);delta=exact.astype(np.float32)
    p.require(np.array_equal(delta.astype(np.float64),exact),'Every seed difference represented exactly in float32')
    p.require(delta.shape==(1,30,192) and baseline.dtype==control.dtype==delta.dtype==np.float32 and np.isfinite(delta).all(),'Full natural committed block')
    nonzero=np.argwhere(delta!=0);p.require(len(nonzero)==a['seed_precision_control']['changed_coordinates']==6,'All precision-induced changes without coordinate selection')
    with (p.OUT/'next_fixed_seed_delta_inputs_v1.npz').open('xb') as f:np.savez_compressed(f,baseline=baseline,control=control,delta=delta)
    baseline_norm=float(np.linalg.norm(baseline.astype(np.float64)));delta_norm=float(np.linalg.norm(exact))
    p.verify(row);p.verify(source)
    plan=dict(status='PROPOSED_REAL_EXACT_SEED_DELTA_VJP',source_binding=source['binding'],parent_binding=p.snapshot(p.NS+'/author_review_v1.json')['binding'],
        seed_package_binding=p.snapshot(p.NS+'/next_fixed_seed_delta_inputs_v1.npz')['binding'],material_bindings=[x['binding'] for x in protocol['materials'] if x['role'] in ('config','checkpoint','bank','cotangents')],
        case='Same Scott26 source0/window0 seed144123 external_speaker2 input_index1 real E9 eval-mode RK4/50',input_shape=[1,34,192],output_seed_shape=[1,30,192],
        delta_recipe='control_seed minus baseline_seed in CPUfloat64 then castfloat32; every coordinate exact; all30x192 retained including zeros',
        exact_delta_float32_verified=True,nonzero_delta_coordinates=6,nonzero_delta_entries=[dict(index=x.tolist(),value=float(delta[tuple(x)])) for x in nonzero],
        baseline_seed_L2=baseline_norm,delta_seed_L2=delta_norm,delta_relative_L2=delta_norm/baseline_norm,
        parameter_VJP_order=['baseline','control','delta'],expected_gradient_digests={'baseline':r['gradient_digests']['baseline_joint'],'control':r['gradient_digests']['control_joint']},
        comparison='Compare actual parameter VJP(delta) with CPUfloat64 VJP(control)-VJP(baseline); record all parameters, differences, norms and sample coordinates',
        scope='Fixed-seed network pullback additivity; model staysfloat32, loss not recomputed; seed deltaexactness does not make network derivative a highprecision oracle',
        numerical_atol=1e-6,numerical_rtol=1e-4,original_gate_unchanged=True,partial_graph=True,fixed_cotangent_not_live_loss=True,
        proposed_parameter_VJPs=3,proposed_field_calls=1000,proposed_owner_seconds=360,proposed_worker_seconds=180,proposed_RSS_bytes=6<<30,proposed_CUDA_allocator_bytes=6<<30,proposed_export_bytes=32<<20,
        implemented=False,execution_ready=False,budget_review_required=True,optimizer_updates=0,training_authorized=False,original_four_window_gate='0/2 unchanged',quality='NOT_EVALUATED',independent_review=False)
    p.save('next_exact_seed_delta_vjp_design_v1.json',plan)
    print(json.dumps(dict(status=plan['status'],seed_relative_delta=plan['delta_relative_L2'],nonzero=6)))


if __name__=='__main__':main()
