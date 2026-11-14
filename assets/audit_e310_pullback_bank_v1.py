# -*- coding: utf-8 -*-
"""CPU preflight on the actual saved anchor; never calls parameter pullback."""
from pathlib import Path
import ast,hashlib,json,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
OUT=ROOT/'logs/e310_individual_intervals_20261015_r2'
SOURCE='assets/audit_e310_pullback_bank_v1.py';ADAPTER='assets/individual_activity_pullback_bank_e310_v1.py'
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,sort_keys=True,allow_nan=False)
    return c.snapshot(OUT/name)['binding']
def prepare():
    c.framework_free();r=read(OUT/'review_v1.json');c.require(r['status']=='PASS_ALL42_INDIVIDUAL_OUTPUT_NORMALS_ONLY','All output directions passed before binding a bank')
    worker=read('logs/e305_restoration_physical_20261015/worker_result_v1.json');raw=worker['raw_binding']
    paths=[SOURCE,ADAPTER,'assets/individual_activity_intervals_e310_v1.py',str(OUT/'review_v1.json'),raw['path'],r['gradient_binding']['path']]
    inputs=[c.snapshot(x) for x in paths];c.require(next(x['binding'] for x in inputs if x['binding']['path']==raw['path'])==raw,'Same real native producer')
    tree=ast.parse((ROOT/ADAPTER).read_bytes());pullback=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='individual_parameter_pullback')
    calls=[n for n in ast.walk(pullback) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='grad']
    c.require(len(calls)==1 and isinstance(calls[0].func.value,ast.Attribute) and calls[0].func.value.attr=='autograd','Native torch autograd only, no callback replacement')
    save('bank_CPU_plan_v1.json',dict(inputs=inputs,CPU_seconds=60,native_autograd_AST_verified=True,new_GPU_calls=0,parameter_VJPs=0,new_updates=0,parameter_pullback_runtime_tested=False))
    print('PREPARED_CPU_REAL_ANCHOR_BANK_ADAPTER')
def main():
    c.framework_free();start=time.monotonic();plan=read(OUT/'bank_CPU_plan_v1.json')
    for row in plan['inputs']:c.verify(row)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,torch
    torch.set_num_threads(1)
    from assets.individual_activity_intervals_e310_v1 import KEYS
    from assets.individual_activity_pullback_bank_e310_v1 import load_individual_output_normals
    r=read(OUT/'review_v1.json');worker=read('logs/e305_restoration_physical_20261015/worker_result_v1.json')
    with np.load(ROOT/worker['raw_binding']['path'],allow_pickle=False) as z:anchor=z['complete_condition_checkpoint_committed'].copy()
    phase=next(x for x in worker['phase_receipts'] if x.get('anchor_state_unchanged'))
    manifest=dict(status='ALL42_REAL_OUTPUT_NORMAL_INPUT_BANK_ONLY',gradient_binding=r['gradient_binding'],region_keys=list(KEYS),committed_float64_bytes_sha256=hashlib.sha256(anchor.tobytes(order='C')).hexdigest(),
        anchor_raw_binding=worker['raw_binding'],temporary_parameter_anchor_hash=phase['temporary_anchor_hash'],B1_hash=worker['B1_hash'],seed=144123,shape=[1,60,192],dtype='float64',
        graph_policy='PhysicalCompleteReference: current expression and generated history dependencies are live; source training policy is unchanged',
        parameter_graph_verification_delegated_to_owned_executor=True,parameter_pullback_runtime_tested=False,GPU_execution_authorized=False,output_review_binding=c.snapshot(OUT/'review_v1.json')['binding'])
    live=torch.from_numpy(anchor);loaded=load_individual_output_normals(ROOT/r['gradient_binding']['path'],manifest,live)
    with np.load(ROOT/r['gradient_binding']['path'],allow_pickle=False) as z:
        errors=[float(np.abs(value.numpy()-z[key]).max()) for key,value in loaded]
    c.require(len(loaded)==42 and max(errors)==0 and not torch.cuda.is_initialized() and time.monotonic()-start<plan['CPU_seconds'],'Actual frozen CPU bank exact and bounded')
    save('output_normal_bank_manifest_v1.json',manifest)
    parameter_map_bytes=156042224*8
    requirements=dict(status='NEXT_FULL_PARAMETER_STAGE_NEEDS_NEW_EXECUTOR_COST_AND_AUTHORIZATION',output_review_passed=True,output_bank_binding=r['gradient_binding'],
        original_parameter_tensors=552,parameter_coordinates_per_map=156042224,parameter_bytes_per_map=parameter_map_bytes,
        required_parameter_maps=42,all42_export_bytes_if_materialized=42*parameter_map_bytes,available_individual_parameter_maps=0,
        actual_forward_anchor_parity_required=True,checkpoint_window_prefix_mask_parity_required=True,full_generated_history_graph_required=True,
        named_layout_and_full_file_checks_required=True,parameter_numerical_direction_checks_required=True,real_stop_and_close_mechanism_required=True,
        each_owned_stage_requires_fresh_parent_factory=True,same_authorized_original_deadline_required=True,
        startup_and_final_hash_export_and_CPU_review_cost_included=True,wall_budget_seconds=None,actual_GPU_cost_seconds=None,
        ordinary_checkpoint_backward_call_counts_must_be_measured=True,do_not_estimate_backward_by_scaling_existing_six_VJP_timings=True,
        next_scope='First measure a predeclared actual individual full/block pullback cost; do not automatically launch42 maps',
        original42_activity_and173_metric_finite_gate_required=True,new_parameter_solution_created=False,GPU_execution_authorized=False,training_admitted=False)
    save('next_parameter_requirements_v1.json',requirements)
    result=dict(status='PASS_REAL_ANCHOR42_BANK_LOADER_AND_NATIVE_VJP_SOURCE_ONLY',plan_binding=c.snapshot(OUT/'bank_CPU_plan_v1.json')['binding'],manifest_binding=c.snapshot(OUT/'output_normal_bank_manifest_v1.json')['binding'],
        output_bank_coordinates_checked=42*11520,maximum_loading_error=max(errors),native_torch_VJP_AST_verified=True,parameter_pullback_runtime_tested=False,
        new_GPU_calls=0,parameter_VJPs=0,new_updates=0,training_admitted=False,CPU_seconds=time.monotonic()-start)
    print(json.dumps(dict(status=result['status'],binding=save('bank_review_v1.json',result))))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:main()
    else:print('DESCRIBE_ONLY_CPU_BANK_PREFLIGHT')
