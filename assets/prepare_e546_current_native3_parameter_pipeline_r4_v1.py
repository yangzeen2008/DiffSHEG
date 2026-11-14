"""CPU-only binding, actual binary boundary, stable-prefix and ownership checks."""
from pathlib import Path
import ast,copy,json,os,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.build_e546_current_native3_parameter_pipeline_r4_v1 import build,function,RUNTIME,TARGET
NS='logs/e546_current_native3_parameter_pipeline_20261020_r4';OUT=ROOT/NS
SUPPORT='assets/current_native3_CPU_support_e546_r4_v1.py'
SOURCE='assets/prepare_e546_current_native3_parameter_pipeline_r4_v1.py'
PREV='logs/e545_current_Wayne_native3_output_cotangent_20261020'
read=lambda p:json.loads((ROOT/p).read_bytes())
bind=lambda p:c.snapshot(p)['binding']


def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)


def check(b):c.require(bind(b['path'])==b,'Unchanged bound input '+b['path'])


def main():
    c.framework_free();resume=sys.argv[1:]==['--resume-plan-only']
    c.require(not (ROOT/'logs/e547_current_native3_parameter_vjp_20261020').exists(),'Actual run unconsumed')
    c.require((not OUT.exists()) if not resume else {p.name for p in OUT.iterdir()}=={'worker_environment_contract_v1.json','CPU_preparation_attempt1_stop_v1.json'},'Fresh preparation or exact before-worker plan stop')
    scope=read(PREV+'/next_CPU_current_native3_parameter_VJP_preparation_scope_v1.json')
    for b in scope['input_bindings']:check(b)
    c.require(scope['new_parameter_VJPs_this_preparation']==0 and scope['future_parameter_VJPs']==1 and not scope['automatic_GPU_execution'],'CPU preparation only')
    base=read('logs/e538_strict_common_anchor_direction01_20261020/execution_plan_v1.json');catalog=read(base['direction_catalog_binding']['path'])
    if not resume:OUT.mkdir()
    runtime,worker=build()
    for path,text in ((RUNTIME,runtime),(TARGET,worker),(SUPPORT,build_support())):
        if resume:c.require((ROOT/path).read_text('utf8')==text,'Unchanged generated source at before-worker resume')
        else:
            with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    paths=[SOURCE,'assets/build_e546_current_native3_parameter_pipeline_r4_v1.py',RUNTIME,TARGET,SUPPORT,
        'assets/current_native3_parameter_vjp_e546_v1.py','assets/current_native3_parameter_review_e546_v1.py',
        'assets/native3_binary_boundary_e546_r2_v1.py','assets/individual_activity_pullback_bank_e310_v1.py','assets/stable_parameter_dot_e406_r2_v1.py']
    plan=copy.deepcopy(base);env=read('logs/e537_direction01_pipeline_preparation_20261020/worker_environment_contract_v1.json')
    if resume:
        c.require(read(NS+'/worker_environment_contract_v1.json')==env,'Original environment unchanged');eb=bind(NS+'/worker_environment_contract_v1.json')
    else:eb=save('worker_environment_contract_v1.json',env)
    plan.update(status='PREPARED_ONE_CURRENT_E521_WAYNE_NATIVE3_PARAMETER_VJP',owner_seconds=2100,
        GPU_worker_seconds=1200,GPU_watchdog_seconds=1230,CPU_review_seconds=420,
        phase_worker_seconds={'Wayne_GPU':1200,'Wayne_CPU':420},phase_watchdog_seconds={'Wayne_GPU':1230,'Wayne_CPU':450},
        final_cleanup_reserve_seconds=150,remaining_phases_reservation='All remaining worker budgets plus150s before each launch',
        maximum_parameter_JVPs=0,maximum_parameter_VJPs=1,new_AD_calls=1,maximum_new_parameter_points=0,
        temporary_state_reconstructions=1,new_unique_parameter_definitions=0,new_parameter_directions=0,
        parameter_map_export_bytes=1248337792,output_bytes=1400<<20,field_cap=1600,expected_fields_per_network=1600,
        expected_actual_field_counts=dict.fromkeys(('joint','audio','expression','gesture'),1600),
        native3_seed_binding=bind(PREV+'/admitted_current_native3_output_seed_v1.json'),
        native3_array_binding=bind(PREV+'/current_native3_output_cotangent_arrays_v1.npz'),
        stable_adjoint_reference_binding=bind(PREV+'/stable_current_native3_output_seed_and_two_JVP_reference_v1.json'),
        named_layout=catalog['named_layout'],review_directions=copy.deepcopy(catalog['directions'][:2]),
        expected_internal_prefix_grad_flags=[False,True,True,True],
        old_predicted_or_archived_output_reuse_authorized='Only byte-parity current E521 reference; never generation conditioning',
        automatic_retries=0,actual_GPU_runtime_exercised=False,training_authorized=False)
    for i,d in enumerate(plan['review_directions']):d['direction_normalized_named_digest']=base['normalized_direction_named_digests'][i]
    plan['GPU_forbidden_scoring_and_old_outputs']=sorted(set(base['GPU_forbidden_scoring_and_old_outputs'])|{
        r['actual_current_JVP_binding']['path'] for r in read(plan['stable_adjoint_reference_binding']['path'])['two_stable_composite_references']})
    plan['worker_environment_contract_binding']=eb
    plan['sources']=base['sources']+[c.snapshot(p) for p in paths]
    plan['small_inputs']=base['small_inputs']+[c.snapshot(b['path']) for b in scope['input_bindings']]
    plan['worker_bindings']=list({b['path']:b for b in base['worker_bindings']+scope['input_bindings']+[eb]+[bind(p) for p in paths]}.values())
    plan['GPU_input_bindings']=base['GPU_input_bindings']+[plan['native3_array_binding']]
    from assets.gpu_read_manifest_e532_v1 import partition
    split=partition(plan);plan['parent_integrity_bindings']=split['CPU_parent_before_after_integrity_bindings']
    protocol=read(plan['original_runtime_protocol_binding']['path'])
    binaries=[b['path'] for b in plan['GPU_input_bindings']]+[s['fixed_primal_reference_binding']['path'] for s in plan['case_specs']]
    binaries += [r['binding']['path'] for r in protocol['materials'] if r['role'] in ('checkpoint','raw_B1')]
    binaries += [catalog['common_materials']['anchor_delta']['binding']['path']]+[d['raw_gradient']['binding']['path'] for d in catalog['directions']]
    binaries += [b['path'] for b in split['GPU_startup_binding_checks']]+[r['binding']['path'] for r in plan['sources']+plan['protected']+split['GPU_post_small_input_checks']]
    binaries=[p for p in binaries if Path(p).suffix.lower() in ('.npz','.bin','.tar','.npy','.pt','.pth')]
    plan['allowed_GPU_binary_inputs']=sorted(set(binaries)-set(plan['GPU_forbidden_scoring_and_old_outputs']))
    c.require(plan['native3_array_binding']['path'] in plan['allowed_GPU_binary_inputs'] and plan['case_specs'][1]['scoring_only_inputs_binding']['path'] not in plan['allowed_GPU_binary_inputs'],'Seed explicitly allowed, scoring GT denied')
    # Bind source derivation: the complete real model/feature/state setup is copied
    # before the old direction materializer; no forward AD remains in the new worker.
    c.require('stream_existing_direction' not in worker and 'run_same_point_direction' not in worker and 'forward_ad' not in worker,'No old JVP or extra direction materialization')
    pullback=(ROOT/'assets/current_native3_parameter_vjp_e546_v1.py').read_text('utf8')
    tree=ast.parse(pullback);calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    c.require(sum(n.func.id=='run_stage0_rollout' for n in calls)==1 and sum(n.func.id=='individual_parameter_pullback' for n in calls)==1
        and "mode='checkpoint'" in pullback and 'set_checkpoint_early_stop(False)' in pullback and "retain_graph=False" in pullback,'One actual full-history checkpoint and pullback only')
    checkpoint_source=(ROOT/'utils/rollout_stage0.py').read_text('utf8')
    c.require('checkpoint(velocity, state, explicit_gt, use_reentrant=False' in checkpoint_source and 'preserve_rng_state=True' in checkpoint_source
        and "mode == \"checkpoint\"" in checkpoint_source and 'output, PREFIX_FRAMES' in checkpoint_source,'Actual explicit-prefix non-reentrant checkpoints and full live generated history')
    cost=save('source_count_and_budget_contract_v1.json',dict(status='CPU_SOURCE_VALIDATED_NOT_ACTUAL_CURRENT_VJP_COST',
        run_stage0_source=bind('utils/rollout_stage0.py'),historical_cost=bind('logs/e414_clock35_repair_20261018/actual_execution_summary_20261018_v1.json'),
        old_fields=2400,removed_ordinary_fields=800,checkpoint_forward_fields=800,maximum_checkpoint_recompute_fields=800,
        required_actual_fields_per_network=1600,actual_current_cost_unknown=True,owner_seconds=2100,
        GPU_worker_seconds=1200,CPU_review_seconds=420,cleanup_reserve_seconds=150,
        no_ordinary_primal_rerun=True,whole_history_prefix_grad_flags=plan['expected_internal_prefix_grad_flags'],
        actual_saved_native3_violation=read(plan['native3_seed_binding']['path'])['native3_violation_scalar'],
        actual_linear_seed_dot_output=read(plan['native3_seed_binding']['path'])['linear_seed_dot_current_output'],
        dot_reference='Exact serialized q times current JVP0/1, not ideal zero or old parameter point',
        minimum_free_GPU_MiB=10240,minimum_available_host_bytes=16<<30,minimum_free_disk_bytes=16<<30))
    pb=save('prepared_one_current_parameter_VJP_plan_v1.json',plan)
    cp=save('CPU_plan_v1.json',dict(prepared_plan_binding=pb,bindings=scope['input_bindings'],source_bindings=[bind(p) for p in paths],
        cost_contract_binding=cost,output_probe=NS+'/exclusive_scientific_output_probe_v1.npz'))
    from assets import current_native3_CPU_support_e546_r4_v1 as support
    support.owned(cp,'--cpu-worker');support.owned(cp,'--boundary-worker');support.test_guard('STOP');support.test_guard('DEADLINE')
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    exits=[]
    from assets import current_native3_owned_runtime_e546_r4_v1 as r
    for phase in ('REPLAY_CPU','BOUNDARY_CPU','STOP','DEADLINE'):
        row=read(NS+'/'+phase+'_owned_outcome_v1.json');c.require(not row['errors'] and row['resources_closed'] and r.closed(row['owned_cleanup']),'All original CPU resources closed')
        p=row['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=p['pid'],native_birth_100ns=p['native_create_time_100ns'])))
    actual=read(NS+'/CPU_actual_preflight_v1.json');c.require(actual['all_six_forbidden_operations_rejected'] and actual['current_saved_q_and_two_JVP_references_exact'],'Actual production binary audit and exact current output references')
    gpu_paths=read(NS+'/CPU_actual_GPU_startup_and_postcheck_paths_v1.json')
    c.require(gpu_paths['all_actual_small_GPU_read_paths_passed'] and len(gpu_paths['denied_opens'])==8,'Both current JVP captures CPU-only, every actual allowed GPU startup/postcheck path passes')
    for b in scope['input_bindings']:check(b)
    for path,text in ((RUNTIME,runtime),(TARGET,worker),(SUPPORT,build_support())):c.require((ROOT/path).read_text('utf8')==text,'Reproducible prepared executor')
    c.require(not r.OUT.exists(),'CPU preparation did not consume real VJP')
    ready=save('independent_preflight_v1.json',dict(status='PASS_E546_CURRENT_NATIVE3_PARAMETER_VJP_CPU_PREPARATION',ready_for_one_current_parameter_VJP=True,
        prepared_plan_binding=pb,cost_contract_binding=cost,actual_CPU_preflight_binding=bind(NS+'/CPU_actual_preflight_v1.json'),
        full_production_GPU_path_replay_binding=bind(NS+'/CPU_actual_GPU_startup_and_postcheck_paths_v1.json'),
        original_process_exit_facts=exits,actual_GPU_model_or_parameter_AD_calls=0,new_output_AD_calls=0,
        real_current_VJP_or_full_three_map_runtime_exercised=False,original_resources_closed=True))
    save('next_one_current_parameter_VJP_scope_v1.json',dict(status='READY_ONE_CURRENT_E521_WAYNE_NATIVE3_PARAMETER_VJP',
        prepared_plan_binding=pb,preflight_binding=ready,input_bindings=[pb,ready]+plan['worker_bindings'],
        scope='A later continuation may execute one owned current E521 Wayne checkpoint parameter VJP using only admitted saved detached native3 q. All13 current reference bytes, original full generated-history graph, source/B1/RNG/versions restoration, one full552-tensor/156042224-coordinate map, stable current direction0/1 adjoints and original resource cleanup mandatory. No ordinary primal rerun, output AD, new parameter direction, finite point, solve, training, other case or automatic retry.',
        owner_seconds=2100,maximum_parameter_VJPs=1,maximum_new_parameter_points=0,maximum_new_parameter_directions=0,
        optimizer_updates=0,automatic_retries=0,minimum_free_GPU_MiB=10240,minimum_available_host_bytes=16<<30,
        minimum_free_disk_bytes=16<<30,resource_preflight_does_not_consume_case=True))
    print(json.dumps(dict(status='PASS_E546_CPU_PREPARATION',new_GPU_calls=0,new_parameter_AD_calls=0,ready_for_one_later_VJP=True)))


def build_support():
    old='assets/direction01_CPU_support_e537_v1.py'
    header="""from pathlib import Path
import json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import current_native3_owned_runtime_e546_r4_v1 as runtime
from assets.prepare_e546_current_native3_parameter_pipeline_r4_v1 import preflight_worker as worker
p=runtime;c=p.c;NS=p.PREP;OUT=ROOT/NS;closed=runtime.closed
SOURCE='assets/current_native3_CPU_support_e546_r4_v1.py'
read=p.read;verify=p.binding_check
def bind(path):return c.snapshot(path)['binding']
def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)
"""
    functions='\n'.join(function(old,n) for n in ('owned','guard_worker','test_guard'))
    functions=functions.replace('E537_NONCE','E546_NONCE').replace('assets/strict_common_anchor_runtime_e537_v1.py',RUNTIME)
    return header+functions+"\nif __name__=='__main__':\n    if sys.argv[1:]==['--cpu-worker']:worker()\n    elif sys.argv[1:]==['--boundary-worker']:worker('BOUNDARY')\n    elif len(sys.argv)==3 and sys.argv[1]=='--guard-worker':guard_worker(sys.argv[2])\n    else:raise SystemExit('Explicit CPU preparation only')\n"


def preflight_worker(mode='NUMERIC'):
    token=read(NS+'/'+('REPLAY_CPU' if mode=='NUMERIC' else 'BOUNDARY_CPU')+'_consumed_v1.json');c.require(os.getppid()==token['parent_pid'] and os.environ.get('E546_NONCE')==token['nonce'],'Original CPU preparation owner')
    check(token['plan_binding']);cp=read(token['plan_binding']['path']);check(cp['prepared_plan_binding']);plan=read(cp['prepared_plan_binding']['path'])
    for b in cp['bindings']+cp['source_bindings']:check(b)
    if mode=='BOUNDARY':return gpu_path_worker(plan)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],c.require)
    from assets.native3_binary_boundary_e546_r2_v1 import install as boundary
    ds=plan['review_directions'];paths=[d['raw_gradient']['binding']['path'] for d in ds]
    inputs=paths+[plan['native3_array_binding']['path'],plan['case_specs'][1]['fixed_primal_reference_binding']['path']]
    ref=read(plan['stable_adjoint_reference_binding']['path'])
    inputs += [r['actual_current_JVP_binding']['path'] for r in ref['two_stable_composite_references']]
    denied=[plan['case_specs'][1]['scoring_only_inputs_binding']['path']]
    boundary(root=ROOT,inputs=inputs,outputs=[cp['output_probe']],denied=denied,require=c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    from fractions import Fraction as F
    from assets.current_native3_parameter_review_e546_v1 import stream
    began=time.monotonic()
    def budget():c.require(time.monotonic()-began<90 and 'torch' not in sys.modules,'CPU preflight90s/no Torch')
    with np.load(ROOT/plan['native3_array_binding']['path'],allow_pickle=False) as z:q=z['cotangent'].copy();anchor=z['original_anchor_committed'].copy()
    with np.load(ROOT/plan['case_specs'][1]['fixed_primal_reference_binding']['path'],allow_pickle=False) as z:
        c.require(anchor.tobytes()==z['fixed_candidate_committed'].tobytes(),'Exact admitted q current anchor')
    for row in ref['two_stable_composite_references']:
        with np.load(ROOT/row['actual_current_JVP_binding']['path'],allow_pickle=False) as z:
            value=sum((F(float(a))*F(float(b)) for a,b in zip(q.ravel(),z['tangent_committed'].ravel())),F())
        c.require(value==F(row['serialized_cotangent_exact_binary_product']),'Every11520 exact serialized current reference products')
    rows=[dict(ds[0]['raw_gradient'],named_digest=ds[0]['direction_raw_named_digest'])]+[dict(d['raw_gradient'],named_digest=d['direction_raw_named_digest']) for d in ds]
    result=stream(root=ROOT,np=np,rows=rows,layout=plan['named_layout'],directions=ds,budget=budget,require=c.require,identity=c.identity,plain=c.plain,prefix_only=True)
    c.require(result['prefix_only'] and not result['full_SHAs_verified'] and result['original_handles_closed'] and result['exact_coordinate_checks'],'Actual historical original-map prefix kernel with exact product samples')
    with (ROOT/cp['output_probe']).open('xb') as f:np.savez(f,cotangent=q);f.flush();os.fsync(f.fileno())
    probe=bind(cp['output_probe'])
    with np.load(ROOT/cp['output_probe'],allow_pickle=False) as z:c.require(z['cotangent'].tobytes()==q.tobytes(),'Real own scientific output hash/readback')
    operations=[('input_write',paths[0],'wb'),('input_append',paths[1],'ab'),('output_recreate',cp['output_probe'],'xb'),
        ('output_overwrite',cp['output_probe'],'wb'),('scoring_GT_read',denied[0],'rb'),('checkpoint_read',read(plan['original_runtime_protocol_binding']['path'])['materials'][0]['binding']['path'],'rb')]
    # Select actual checkpoint by role, independently of material ordering.
    operations[-1]=('checkpoint_read',next(r['binding']['path'] for r in read(plan['original_runtime_protocol_binding']['path'])['materials'] if r['role']=='checkpoint'),'rb')
    rejected=[]
    for name,path,mode in operations:
        error=None
        try:
            with (ROOT/path).open(mode):pass
        except RuntimeError as exc:error=str(exc)
        c.require(error is not None,'Forbidden scientific operation rejected before bytes: '+name);rejected.append(dict(operation=name,path=path,error=error))
    c.require(bind(cp['output_probe'])==probe,'Own archive unchanged after denied writes')
    for d in ds:c.require(c.identity(c.plain(ROOT/d['raw_gradient']['binding']['path']))==d['raw_gradient']['identity'],'Input map identities unchanged after denied writes')
    budget();save('CPU_actual_preflight_v1.json',dict(status='PASS_REAL_CURRENT_REFERENCES_BINARY_BOUNDARY_AND_HISTORICAL_MAP_PREFIX',
        stable_prefix=result,current_saved_q_and_two_JVP_references_exact=True,all_six_forbidden_operations_rejected=True,
        rejected_operations=rejected,own_output_binding=probe,actual_production_boundary_used=True,
        full_new_gradient_map_not_available=True,full_stream_runtime_not_measured=True,new_GPU_calls=0,new_AD_calls=0,CPU_seconds=time.monotonic()-began))


def gpu_path_worker(plan):
    c.framework_free();began=time.monotonic()
    from assets.strict_gpu_input_audit_e533_v1 import install as strict
    from assets.native3_binary_boundary_e546_r2_v1 import install as binary
    split=strict(plan,ROOT,c.require)
    binary(root=ROOT,inputs=plan['allowed_GPU_binary_inputs'],outputs=[NS+'/GPU_policy_unused_output_v1.npz',NS+'/GPU_policy_unused_map.bin'],
        denied=plan['GPU_forbidden_scoring_and_old_outputs'],require=c.require)
    reads=list(split['GPU_startup_binding_checks'])+plan['GPU_input_bindings']+[r['binding'] for r in plan['sources']+plan['protected']+split['GPU_post_small_input_checks']]
    reads += [s['fixed_primal_reference_binding'] for s in plan['case_specs']]
    for b in reads:
        c.require(b['bytes']<64<<20,'CPU path replay limited to actual small scientific inputs, not full checkpoint/maps');check(b)
    denied=[]
    for path in split['GPU_denied_paths_preserved']:
        error=None
        try:
            with (ROOT/path).open('rb'):pass
        except RuntimeError as exc:error=str(exc)
        c.require(error is not None,'Actual GPU forbidden path denied before bytes');denied.append(dict(path=path,error=error))
    c.framework_free();save('CPU_actual_GPU_startup_and_postcheck_paths_v1.json',dict(status='PASS_ALL_PRODUCTION_GPU_SMALL_READ_PATHS_AND_EIGHT_DENIALS',
        all_actual_small_GPU_read_paths_passed=True,actual_binding_checks=len(reads),denied_opens=denied,
        no_checkpoint_or_parameter_map_content_read=True,new_GPU_calls=0,new_AD_calls=0,CPU_seconds=time.monotonic()-began))


if __name__=='__main__':main()
