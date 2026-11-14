"""CPU preflight for case-aware VJPs and stable shared-gradient streaming."""
from pathlib import Path
from fractions import Fraction as F
import ast, copy, json, os, sys, time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.build_e556_two_case_parameter_pipeline_v1 import build,function,RUNTIME,TARGET
NS='logs/e556_two_case_parameter_pipeline_20261020';OUT=ROOT/NS
PREV='logs/e555_two_case_native4_output_cotangent_20261020'
SOURCE='assets/prepare_e556_two_case_parameter_pipeline_v1.py'
SUPPORT='assets/two_case_native4_CPU_support_e556_v1.py'
read=lambda path:json.loads((ROOT/path).read_bytes())
bind=lambda path:c.snapshot(path)['binding']


def check(binding):c.require(bind(binding['path'])==binding,'Exact CPU preparation binding '+binding['path'])


def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)


def build_support():
    header='''from pathlib import Path
import json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import two_case_native4_owned_runtime_e556_v1 as runtime
from assets.prepare_e556_two_case_parameter_pipeline_v1 import preflight_worker as worker
p=runtime;c=p.c;NS=p.PREP;OUT=ROOT/NS;closed=runtime.closed
SOURCE='assets/two_case_native4_CPU_support_e556_v1.py'
read=p.read;verify=p.binding_check
def bind(path):return c.snapshot(path)['binding']
def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)
'''
    funcs='\n'.join(function('assets/current_native3_CPU_support_e546_r4_v1.py',n) for n in ('owned','guard_worker','test_guard'))
    funcs=funcs.replace('E546_NONCE','E556_NONCE').replace('assets/current_native3_owned_runtime_e546_r4_v1.py',RUNTIME).replace('2099*10**9','3599*10**9').replace('2100*10**9','3600*10**9')
    return header+funcs+"\nif __name__=='__main__':\n    if sys.argv[1:]==['--cpu-worker']:worker()\n    elif sys.argv[1:]==['--boundary-worker']:worker('BOUNDARY')\n    elif len(sys.argv)==3 and sys.argv[1]=='--guard-worker':guard_worker(sys.argv[2])\n    else:raise SystemExit('Explicit CPU preparation entry only')\n"


def main():
    c.framework_free();c.require(not OUT.exists(),'One fresh CPU preparation namespace')
    scope_path=PREV+'/next_CPU_two_case_parameter_VJP_pipeline_scope_v1.json';scope=read(scope_path)
    for b in scope['input_bindings']:check(b)
    base=read('logs/e538_strict_common_anchor_direction01_20261020/execution_plan_v1.json');catalog=read(base['direction_catalog_binding']['path'])
    runtime,worker=build()
    c.require((ROOT/RUNTIME).read_text('utf8')==runtime and (ROOT/TARGET).read_text('utf8')==worker,'Exactly reproducible case-aware executor')
    with (ROOT/SUPPORT).open('x',encoding='utf8',newline='\n') as f:f.write(build_support())
    sources=[SOURCE,'assets/build_e556_two_case_parameter_pipeline_v1.py',RUNTIME,TARGET,SUPPORT,
        'assets/case_native4_parameter_vjp_e556_v1.py','assets/shared_native4_parameter_review_e556_v1.py',
        'assets/native3_binary_boundary_e546_r2_v1.py','assets/individual_activity_pullback_bank_e310_v1.py','assets/stable_parameter_dot_e406_r2_v1.py']
    for path in sources:compile((ROOT/path).read_text('utf8'),path,'exec')
    pullback=(ROOT/sources[5]).read_text('utf8');tree=ast.parse(pullback)
    calls=[n.func.id for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    c.require(calls.count('run_stage0_rollout')==calls.count('individual_parameter_pullback')==1
        and "mode='checkpoint'" in pullback and 'set_checkpoint_early_stop(False)' in pullback
        and "plan['case_specs'][1]" not in pullback and "plan['case_index']" in pullback,'One unchanged full-history pullback, explicit case index')
    OUT.mkdir();environment=read('logs/e537_direction01_pipeline_preparation_20261020/worker_environment_contract_v1.json');eb=save('worker_environment_contract_v1.json',environment)
    seed_binding=bind(PREV+'/admitted_two_case_native4_output_seeds_v1.json');seed=read(seed_binding['path'])
    plan=copy.deepcopy(base);directions=copy.deepcopy(catalog['directions'][:2])
    for i,d in enumerate(directions):d['direction_normalized_named_digest']=base['normalized_direction_named_digests'][i]
    old_gpu=read('logs/e547_current_native3_parameter_vjp_20261020/Wayne_GPU/GPU_worker_result_v1.json')
    third=read('logs/e551_current_gradient_two_case_response_20261020/REFERENCE_CPU/actual_full_stable_current_gradient_reference_v1.json')
    directions.append(dict(index=2,column='current_Wayne_native3_negative_gradient',raw_gradient={k:old_gpu['map_row'][k] for k in ('binding','identity')},
        direction_raw_named_digest=old_gpu['map_row']['named_digest'],direction_sign=-1,raw_normalizer=third['normalizer'],
        direction_normalized_named_digest=third['rounded_direction_named_digest']))
    plan.update(status='PREPARED_TWO_CASE_E521_NATIVE4_PARAMETER_VJPS',owner_seconds=3600,
        phase_worker_seconds=dict(Scott_GPU=1200,Wayne_GPU=1200,SHARED_CPU=900),phase_watchdog_seconds=dict(Scott_GPU=1230,Wayne_GPU=1230,SHARED_CPU=930),
        final_cleanup_reserve_seconds=150,maximum_parameter_VJPs=2,maximum_parameter_JVPs=0,new_AD_calls=2,
        temporary_state_reconstructions=2,new_unique_parameter_definitions=0,maximum_new_parameter_points=0,new_parameter_directions=0,
        parameter_map_export_bytes_each=1248337792,output_bytes=2800<<20,field_cap=1600,expected_fields_per_network=1600,
        expected_actual_field_counts=dict.fromkeys(('joint','audio','expression','gesture'),1600),expected_internal_prefix_grad_flags=[False,True,True,True],
        native4_seed_binding=seed_binding,native4_array_binding=seed['array_binding'],review_directions=directions,named_layout=catalog['named_layout'],
        worker_environment_contract_binding=eb,automatic_retries=0,actual_GPU_runtime_exercised=False,training_authorized=False)
    captures=[]
    design=read(seed['design_binding']['path'])
    for case in design['cases']:captures.extend(case['array_bindings'][2:])
    plan['GPU_forbidden_scoring_and_old_outputs']=sorted(set(base['GPU_forbidden_scoring_and_old_outputs'])|{b['path'] for b in captures})
    source_bindings=[bind(x) for x in sources]
    plan['sources']=base['sources']+[c.snapshot(x) for x in sources]
    plan['small_inputs']=base['small_inputs']+[c.snapshot(b['path']) for b in scope['input_bindings']]
    plan['worker_bindings']=list({b['path']:b for b in base['worker_bindings']+scope['input_bindings']+[eb]+source_bindings}.values())
    plan['GPU_input_bindings']=base['GPU_input_bindings']+[seed['array_binding']]
    from assets.gpu_read_manifest_e532_v1 import partition
    split=partition(plan);plan['parent_integrity_bindings']=split['CPU_parent_before_after_integrity_bindings']
    protocol=read(plan['original_runtime_protocol_binding']['path'])
    binaries=[b['path'] for b in plan['GPU_input_bindings']]+[s['fixed_primal_reference_binding']['path'] for s in plan['case_specs']]
    binaries += [r['binding']['path'] for r in protocol['materials'] if r['role'] in ('checkpoint','raw_B1')]
    binaries += [catalog['common_materials']['anchor_delta']['binding']['path']]+[d['raw_gradient']['binding']['path'] for d in catalog['directions']]
    binaries += [b['path'] for b in split['GPU_startup_binding_checks']]+[r['binding']['path'] for r in plan['sources']+plan['protected']+split['GPU_post_small_input_checks']]
    plan['allowed_GPU_binary_inputs']=sorted({p for p in binaries if Path(p).suffix.lower() in ('.npz','.bin','.tar','.npy','.pt','.pth')}-set(plan['GPU_forbidden_scoring_and_old_outputs']))
    c.require(seed['array_binding']['path'] in plan['allowed_GPU_binary_inputs'] and not set(plan['allowed_GPU_binary_inputs'])&set(plan['GPU_forbidden_scoring_and_old_outputs']),'Seeds allowed, both own GT/all current JVP archives remain CPU-only')
    pb=save('prepared_two_case_parameter_VJP_plan_v1.json',plan)
    cp=save('CPU_plan_v1.json',dict(prepared_plan_binding=pb,bindings=scope['input_bindings'],source_bindings=source_bindings,
        output_probe=NS+'/actual_seed_archive_copy_v1.npz',captures=captures))
    from assets import two_case_native4_CPU_support_e556_v1 as support
    support.owned(cp,'--cpu-worker');support.owned(cp,'--boundary-worker');support.test_guard('STOP');support.test_guard('DEADLINE')
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    exits=[]
    for phase in ('REPLAY_CPU','BOUNDARY_CPU','STOP','DEADLINE'):
        out=read(NS+'/'+phase+'_owned_outcome_v1.json');c.require(not out['errors'] and out['resources_closed'] and support.closed(out['owned_cleanup']),'All actual preparation resources closed')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    actual=read(NS+'/CPU_actual_preflight_v1.json');paths=read(NS+'/CPU_actual_GPU_startup_and_postcheck_paths_v1.json')
    c.require(actual['six_actual_seed_JVP_products_exact'] and actual['actual_production_prefix_only'] and paths['all_actual_small_GPU_read_paths_passed'],'Current actual seeds/pairings and production GPU read paths')
    cost=save('execution_budget_and_scope_v1.json',dict(status='SOURCE_AND_CPU_ONLY_NO_ACTUAL_NEW_VJP_COST',owner_seconds=3600,
        GPU_worker_seconds_each=1200,shared_CPU_seconds=900,cleanup_reserve_seconds=150,
        GPU_calls_per_network_per_case=1600,two_raw_map_bytes=2496675584,shared_review_bytes=6241688960,
        minimum_free_GPU_MiB=10240,minimum_available_host_bytes=16<<30,minimum_free_disk_bytes=16<<30,
        no_ordinary_primal_rerun=True,actual_two_case_GPU_cost_unknown=True,new_GPU_calls=0,new_AD_calls=0))
    ready=save('independent_preflight_v1.json',dict(status='PASS_E556_TWO_CASE_PARAMETER_PIPELINE_CPU_PREPARATION',ready_for_two_case_parameter_VJP=True,
        prepared_plan_binding=pb,cost_contract_binding=cost,actual_numeric_binding=bind(NS+'/CPU_actual_preflight_v1.json'),
        actual_GPU_read_paths_binding=bind(NS+'/CPU_actual_GPU_startup_and_postcheck_paths_v1.json'),original_process_exit_facts=exits,
        actual_GPU_model_or_parameter_AD_calls=0,new_output_AD_calls=0,original_resources_closed=True,full_new_maps_or_shared_norm_unknown=True))
    save('next_two_case_parameter_VJP_scope_v1.json',dict(status='READY_ONE_SEQUENTIAL_TWO_CASE_NATIVE4_PARAMETER_VJP_ATTEMPT',
        prepared_plan_binding=pb,preflight_binding=ready,input_bindings=[pb,ready]+plan['worker_bindings'],owner_seconds=3600,
        scope='One named actual Scott thenWayne full-history current-E521 parameter VJP using only the admitted detached case-local seeds; full five-map stable shared CPU review and all original restoration/cleanup required. If live resource admission fails, consume no case. No new output AD, JVP, parameter direction/point, fitted coefficient, solver, training, third case, automatic retry or subsequent batch. Elapsed-time permission already provided by user; do not ask again.',
        maximum_parameter_VJPs=2,maximum_new_parameter_points=0,maximum_new_parameter_directions=0,optimizer_updates=0,automatic_retries=0,
        minimum_free_GPU_MiB=10240,minimum_available_host_bytes=16<<30,minimum_free_disk_bytes=16<<30))
    c.require(not (ROOT/'logs/e557_two_case_native4_parameter_vjp_20261020').exists(),'Preparation has not consumed actual GPU attempt')
    print(json.dumps(dict(status='PASS_E556_CPU_PREPARATION',new_GPU_calls=0,new_AD_calls=0,ready_one_later_two_case_attempt=True)))


def preflight_worker(mode='NUMERIC'):
    token=read(NS+'/'+('REPLAY_CPU' if mode=='NUMERIC' else 'BOUNDARY_CPU')+'_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E556_NONCE')==token['nonce'],'Original CPU preparation identity')
    check(token['plan_binding']);cp=read(token['plan_binding']['path']);check(cp['prepared_plan_binding']);plan=read(cp['prepared_plan_binding']['path'])
    for b in cp['bindings']+cp['source_bindings']:check(b)
    if mode=='BOUNDARY':return gpu_path_worker(plan)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(plan['platform_binding']['path'])['actual_metadata'],c.require)
    ds=plan['review_directions'];paths=[d['raw_gradient']['binding']['path'] for d in ds]
    allowed=paths+[plan['native4_array_binding']['path']]+[s['fixed_primal_reference_binding']['path'] for s in plan['case_specs']]+[b['path'] for b in cp['captures']]
    denied=[s['scoring_only_inputs_binding']['path'] for s in plan['case_specs']]
    from assets.native3_binary_boundary_e546_r2_v1 import install as boundary
    boundary(root=ROOT,inputs=allowed,outputs=[cp['output_probe']],denied=denied,require=c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np
    began=time.monotonic()
    def budget():c.require(time.monotonic()-began<90 and 'torch' not in sys.modules,'Actual CPU prefix90s/no Torch')
    seed=read(plan['native4_seed_binding']['path']);products=[]
    with np.load(ROOT/plan['native4_array_binding']['path'],allow_pickle=False) as z:
        for i,(label,case) in enumerate(zip(('Scott','Wayne'),seed['cases'])):
            q=z[label+'_cotangent'].copy();anchor=z[label+'_original_anchor_committed'].copy()
            with np.load(ROOT/plan['case_specs'][i]['fixed_primal_reference_binding']['path'],allow_pickle=False) as ref:
                c.require(anchor.dtype==ref['fixed_candidate_committed'].dtype and anchor.tobytes()==ref['fixed_candidate_committed'].tobytes(),'Both admitted current output anchors exact')
            for j,b in enumerate(cp['captures'][i*3:(i+1)*3]):
                with np.load(ROOT/b['path'],allow_pickle=False) as capture:v=capture['tangent_committed'].copy()
                value=sum((F(float(a))*F(float(b)) for a,b in zip(q.ravel(),v.ravel())),F(0))
                c.require(str(value)==case['composite_JVP_pairs'][j]['output_AD_exact_product'],'All six original actual binary seed/JVP products')
                products.append(dict(case_index=i,direction_index=j,exact_product=str(value)))
    # These are actual historical maps used only to exercise arithmetic, not claimed new native4 VJPs.
    rows=[dict(ds[i]['raw_gradient'],named_digest=ds[i]['direction_raw_named_digest']) for i in (0,1,0,1,2)]
    from assets.shared_native4_parameter_review_e556_v1 import stream,compare
    result=stream(root=ROOT,np=np,rows=rows,layout=plan['named_layout'],directions=ds,budget=budget,require=c.require,identity=c.identity,plain=c.plain,prefix_only=True)
    review=compare(result,None,c.require,allow_prefix=True)
    c.require(result['prefix_only'] and not result['full_SHAs_verified'] and result['coordinates']==262144 and result['original_handles_closed'],'Production five-handle prefix and exact sums/products; no full new gradient')
    data=(ROOT/plan['native4_array_binding']['path']).read_bytes()
    with (ROOT/cp['output_probe']).open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    c.require((ROOT/cp['output_probe']).read_bytes()==data,'Real admitted archive exclusive copy/readback')
    checkpoint=next(r['binding']['path'] for r in read(plan['original_runtime_protocol_binding']['path'])['materials'] if r['role']=='checkpoint')
    rejected=[]
    for name,path,mode in [('source_append',paths[0],'ab'),('output_recreate',cp['output_probe'],'xb'),('Scott_GT',denied[0],'rb'),('Wayne_GT',denied[1],'rb'),('checkpoint',checkpoint,'rb')]:
        try:
            with (ROOT/path).open(mode):pass
        except RuntimeError as exc:rejected.append(dict(operation=name,error=str(exc)))
        else:raise RuntimeError('Production CPU boundary failed '+name)
    budget();save('CPU_actual_preflight_v1.json',dict(status='PASS_ACTUAL_TWO_CASE_REFERENCES_AND_FIVE_MAP_ARITHMETIC_PREFIX',
        actual_production_prefix_only=True,stable_historical_prefix=result,stable_historical_prefix_review=review,
        six_actual_seed_JVP_products_exact=True,actual_seed_JVP_products=products,denied_operations=rejected,
        no_new_native4_parameter_maps=True,full_new_map_runtime_unknown=True,new_GPU_calls=0,new_AD_calls=0,CPU_seconds=time.monotonic()-began))


def gpu_path_worker(plan):
    c.framework_free();began=time.monotonic()
    from assets.strict_gpu_input_audit_e533_v1 import install as strict
    from assets.native3_binary_boundary_e546_r2_v1 import install as binary
    split=strict(plan,ROOT,c.require)
    binary(root=ROOT,inputs=plan['allowed_GPU_binary_inputs'],outputs=[NS+'/GPU_policy_unused_output_v1.npz',NS+'/GPU_policy_unused_map.bin'],denied=plan['GPU_forbidden_scoring_and_old_outputs'],require=c.require)
    reads=list(split['GPU_startup_binding_checks'])+plan['GPU_input_bindings']+[r['binding'] for r in plan['sources']+plan['protected']+split['GPU_post_small_input_checks']]
    reads += [s['fixed_primal_reference_binding'] for s in plan['case_specs']]
    for b in reads:c.require(b['bytes']<64<<20,'Replay actual small GPU inputs only');check(b)
    rejected=[]
    for path in split['GPU_denied_paths_preserved']:
        try:
            with (ROOT/path).open('rb'):pass
        except RuntimeError as exc:rejected.append(dict(path=path,error=str(exc)))
        else:raise RuntimeError('Production GPU denied path admitted '+path)
    c.framework_free();save('CPU_actual_GPU_startup_and_postcheck_paths_v1.json',dict(status='PASS_PRODUCTION_GPU_READ_PATHS_AND_ALL_DENIALS',
        all_actual_small_GPU_read_paths_passed=True,actual_binding_checks=len(reads),denied_opens=rejected,
        no_checkpoint_or_parameter_map_content_read=True,new_GPU_calls=0,new_AD_calls=0,CPU_seconds=time.monotonic()-began))


if __name__=='__main__':main()
