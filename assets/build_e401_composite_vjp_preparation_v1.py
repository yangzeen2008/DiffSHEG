# -*- coding: utf-8 -*-
"""Prepare one fixed-output-seed full-network pullback; never execute it."""
from pathlib import Path
import ast,hashlib,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/build_e401_composite_vjp_preparation_v1.py'
NS='logs/e401_composite_vjp_preparation_20261018';OUT=ROOT/NS
PROBE='assets/probe_e401_composite_vjp_v1.py';REVIEW='assets/audit_e401_composite_vjp_v1.py'
COORD='logs/run_e401_composite_vjp_pipeline_20261018_v1.py';START='assets/start_e401_composite_vjp_v1.py'
OLD='logs/e370_all_jerk_preparation_20261018/'
PRIOR='logs/e400_composite_output_cotangent_20261018/'
LABEL='composite_output';FILE_BYTES=1248337792

def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    with (OUT/name).open('xb') as f:
        f.write((json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8'));f.flush();os.fsync(f.fileno())
    return c.snapshot(NS+'/'+name)['binding']
def once(text,old,new):
    c.require(text.count(old)==1,'Exact unique adaptation boundary: '+old[:70]);return text.replace(old,new)
def renamed(text):
    return text.replace('e370_all_jerk','e401_composite_vjp').replace('E370','E401').replace('ALL_JERK','COMPOSITE_OUTPUT').replace('all_jerk_interior',LABEL).replace('one-all-jerk','one-composite-output').replace('one-all-jerk','one-composite-output').replace('ONE_ALL_JERK','ONE_COMPOSITE_OUTPUT').replace('one-all-jerk','one-composite-output')

def main():
    c.framework_free();began=time.monotonic();c.require(not OUT.exists(),'Fresh CPU-only composite preparation')
    def budget():c.require(time.monotonic()-began<90,'CPU preparation90 seconds')
    accepted=read(PRIOR+'execution_summary_20261018_v1.json');scope_b=accepted['next_CPU_scope_binding']
    c.require(c.snapshot(scope_b['path'],budget)['binding']==scope_b,'Accepted CPU-only executor preparation scope')
    scope=read(scope_b['path']);old=read(OLD+'protocol_v1.json');old_result=read(OLD+'execution_result_20261018_v1.json')
    for key in ('output_cotangent_binding','independent_seed_review_binding','original_reference_protocol_binding','composite_math_packet_binding'):
        b=scope[key];c.require(c.snapshot(b['path'],budget)['binding']==b,'Fixed E400 admitted seed/reference input')
    from assets.finalize_e400_composite_output_v1 import arrays
    a=arrays(scope['output_cotangent_binding']['path']);q=a['cotangent'][1];aq=a['independent_cotangent'][1];anchor=a['original_anchor_committed'][1]
    c.require(len(q)==11520 and a['cotangent'][0]==(1,60,192) and a['cotangent'][2]=='<f8' and any(q),'Actual complete output seed, no autograd rerun')
    seed_review=read(scope['independent_seed_review_binding']['path']);targets=scope['future_adjoint_primary_targets']
    c.require(seed_review['status']=='PASS_E400_SERIALIZED_OUTPUT_SEED_AND20_REAL_JVPS' and len(targets)==20,'All original real seed adjoints admitted')
    for row,target in zip(seed_review['real20_JVP_pairings'],targets):c.require(row['direction_index']==target['direction_index'] and row['actual_output_seed_pairing']==target['actual_admitted_q_dot_saved_JVP'],'Actual pairings, never zero-filled')
    info_path=old_result['parameter_information_manifest_binding']['path'];info=read(info_path)
    c.require(info['current_gradient_anchor_hash']==old['temporary_anchor_hash'] and info['B1_hash']==old['B1_hash'] and len(info['current20_maps'])==20,'Original20 complete parameter covectors at E346/B1')
    c.require(hashlib.sha256(anchor.tobytes()).hexdigest()==old['fixed_output_sha256'],'Actual admitted seed is at same archived E346 output')
    baseline=(ROOT/'assets/probe_e370_all_jerk_v1.py').read_text('utf8');worker=renamed(baseline)
    worker=once(worker,"int(gpu[2])>=8192,'Fresh bound GPU8GiB'","int(gpu[2])>=10240,'Fresh bound GPU10GiB'")
    # Transfer genuine same-host platform cache before torch import, so its
    # Windows version probe cannot create an unowned cmd child.
    worker=once(worker,"    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))\n    import numpy as np", "    from assets.worker_platform_cache_e390_v1 import install\n    install(load('platform_metadata_v1.json')['actual_metadata'],require)\n    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))\n    import numpy as np")
    begin=worker.index('                            from assets.all_jerk_scalar_e370_v1 import scalar as physical_scalar') if 'from assets.all_jerk_scalar_e370_v1' in worker else worker.index('                            from assets.all_jerk_scalar_e370_v1')
    end=worker.index('                                def backward():',begin)
    replacement="""                            with np.load(ROOT/material['output_seed'],allow_pickle=False) as qfile:
                                q_all=qfile['cotangent'].copy();q_analytic=qfile['independent_cotangent'].copy();q_anchor=qfile['original_anchor_committed'].copy()
                            require(q_all.shape==q_analytic.shape==(1,60,192) and q_all.dtype==q_analytic.dtype==np.float64 and np.isfinite(q_all).all() and np.any(q_all),'Admitted E400 full detached CPU output seed')
                            require(np.array_equal(committed.detach().cpu().numpy(),q_anchor),'Seed at exact committed E346 output')
                            require(__import__('hashlib').sha256(committed.detach().cpu().numpy().tobytes(order='C')).hexdigest()==protocol['fixed_output_sha256'],'Exact E346 committed bytes before backward')
                            for metric_index,(method,spec,retain) in enumerate(zip(protocol['metric_order'],protocol['metric_specs'],protocol['VJP_retain_graph'])):
                                budget();q_cpu=q_all;require(__import__('hashlib').sha256(q_cpu.tobytes(order='C')).hexdigest()==spec['normal_sha256'],'Exact admitted composite output-seed bytes/order');q_bank=torch.from_numpy(q_cpu).to(committed.device)
                                q_error=float(np.abs(q_cpu-q_analytic).max());q_tolerance=1e-10+1e-8*float(np.abs(q_analytic).max())
                                require(np.all(np.abs(q_cpu-q_analytic)<=1e-10+1e-8*np.abs(q_analytic)) and not q_bank.requires_grad,'Preserve frozen CPU seed, no extra GPU output AD or retuned weights')
                                P=(committed*q_bank).sum()
                                require(abs(float(P.detach())-spec['scalar_value'])<=1e-10+1e-9*abs(spec['scalar_value']),'Linear seed dot Y at fixed E346, not nonlinear physical scalar away from anchor')
                                raw[method+'_admitted_CPU_output_cotangent']=q_bank.detach().cpu().numpy().copy();raw[method+'_analytic_CPU_output_cotangent']=q_analytic.copy()
"""
    worker=worker[:begin]+replacement+worker[end:]
    worker=once(worker,'del gradients,q_bank,q_direct,P','del gradients,q_bank,P')
    # Keep full named export and source/RNG/object restoration byte-for-byte.
    for first,last in [('    def export_gradient(', '    def run_phase('),("                require(digest(model.state_dict())==anchor_hash",'    for label,cls in')]:
        c.require(worker[worker.index(first):worker.index(last,worker.index(first))]==baseline[baseline.index(first):baseline.index(last,baseline.index(first))],'Unchanged real full export and restoration blocks')
    coord=renamed((ROOT/'logs/run_e370_all_jerk_pipeline_20261018_v1.py').read_text('utf8'))
    coord=once(coord,"'PASS_TWENTY_E346_COVECTORS_AND_EIGHT_SUPPORT_RECOVERIES_CPU_REVIEW'","'PASS_ONE_COMPOSITE_PARAMETER_MAP_AND20_ADJOINTS_CPU_REVIEW'")
    coord=once(coord,"review['all68_full_input_SHAs_verified']","review['all21_full_input_SHAs_verified']")
    coord=coord.replace('full68-stream','full21-stream').replace('Actual one-all-jerk','Actual one-composite-output')
    # This coordinator's native smoke remains the real two-process nested-Job
    # containment check. It does not import or substitute a model.
    start=renamed((ROOT/'assets/start_e370_all_jerk_v1.py').read_text('utf8'))
    rb=start.index('def ready():');re=start.index('\n\ndef run_authorized():',rb)
    ready="""def ready():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    review=p.load('prepared_review_v1.json');native=p.load('native_smoke_result_v1.json');plan=p.load('CPU_review_plan_v1.json')
    p.require(review['status']=='PASS_E401_CPU_SEED_SOURCE_AND_COST_PREPARATION' and review['real_admitted_output_seed_checked'] and review['new_model_calls']==0,'Actual E400 seed and frozen real executor source, no surrogate network test')
    clean=native['owned_cleanup'];p.require(native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP' and not native['errors'] and clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],'Real CPU nested Job/shared clock/kill and original handle closure')
    p.require(plan['expected_full_files']==21 and plan['expected_full_stream_bytes']==26215093632 and plan['CPU_seconds']==180 and protocol['watchdog_seconds']+plan['CPU_seconds']+protocol['cleanup_reserve_seconds']==900,'Shared900 includes CPU full21-file review and cleanup reserve')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Large original material identity; full SHA deferred to authorized runtime')
    for row in plan['existing20_files']:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'All20 original parameter map identities before run')
    p.require(not any((p.OUT/x).exists() for x in ('pipeline_deadline_v1.json','run_consumed_v1.json','user_authorization_v1.json','worker_result_v1.json','root_attempt_v1.json')),'CPU preparation has not authorized or attempted GPU')
    b=p.save('startup_acceptance_v1.json',dict(status='PASS_ONE_COMPOSITE_OUTPUT_STARTUP_CHECKS_GPU_NOT_STARTED',protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],native_smoke_binding=p.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'],prepared_review_binding=p.snapshot(p.NS+'/prepared_review_v1.json')['binding'],GPU_started=False,new_case_parameter_VJPs_not_measured=True,parameter_graph_and_GPU_resource_preflight_pending=True,shared_seconds=900,maximum_parameter_VJPs=1,new_parameter_points=0,correction_solves=0,training_authorized=False))
    print(json.dumps(dict(status='PASS_E401_STARTUP_READY_NO_GPU',binding=b)),flush=True)
"""
    start=start[:rb]+ready+start[re:]
    texts={PROBE:worker,COORD:coord,START:start}
    c.require((ROOT/REVIEW).is_file(),'Concrete future CPU reviewer source exists')
    for path,text in texts.items():ast.parse(text);c.require(not (ROOT/path).exists(),'New source destination')
    # Frozen source audit: original reference graph and VJP primitive retained;
    # output autograd removed because q already exists and must remain fixed.
    tree=ast.parse(worker)
    c.require(not any(isinstance(n,ast.Call) and ast.unparse(n.func) in ('torch.autograd.grad','torch.Tensor.backward') for n in ast.walk(tree)),'No new output autograd call in worker')
    c.require(worker.count('pairs=individual_parameter_pullback(committed,params,q_bank,retain_graph=retain)')==1 and "mode='normal'" in worker and "mode='checkpoint'" in worker,'One original reverse primitive and both actual forward parity paths')
    c.require('q_direct' not in worker and 'physical_scalar(' not in worker,'No unintended old objective path')
    for path,text in texts.items():
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    for row in old['sources']+old['protected']:c.verify(row,budget)
    keep={'checkpoint','config','bank','raw_B1','anchor_raw','anchor_delta','normal_manifest','full_floors','quality_requirements','guard_coverage','native_intervals'}
    materials=[r for r in old['materials'] if r['role'] in keep]
    for role,path in [('output_seed',scope['output_cotangent_binding']['path']),('seed_review',scope['independent_seed_review_binding']['path']),('composite_packet',scope['composite_math_packet_binding']['path']),('current20_manifest',info_path),('accepted_CPU_scope',scope_b['path'])]:materials.append(dict(role=role,**c.snapshot(path,budget)))
    for row in materials:
        if row['binding']['bytes']<4<<20:c.verify(dict(binding=row['binding'],identity=row['identity']),budget)
        else:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Large original material identity, not new full SHA')
    existing=[]
    for i,m in enumerate(info['current20_maps']):
        identity=c.identity(c.plain(ROOT/m['binding']['path']));c.require(identity['size']==FILE_BYTES,'Complete original map size')
        # Compare against the captured identity of the accepted actual JVP run,
        # rather than silently accepting an arbitrary new map with the old SHA.
        cap=scope['original20_capture_bindings'][i];direction_protocol=read(str(Path(cap['path']).parent/'protocol_v1.json').replace('\\','/'))
        direction_row=next(r for r in direction_protocol['materials'] if r['role']=='direction')
        c.require(direction_row['binding']==m['binding'] and direction_row['identity']==identity,'Original20 map order and saved identities from real JVP execution')
        existing.append(dict(role='current%02d'%i,binding=m['binding'],identity=identity,named_digest=m['named_digest']))
    OUT.mkdir();cost=save('measured_history_and_fixed_budget_v1.json',dict(status='HISTORICAL_E370_REFERENCE_NOT_NEW_COMPOSITE_COST_MEASUREMENT',historical_result_binding=c.snapshot(OLD+'execution_result_20261018_v1.json',budget)['binding'],historical_GPU_parent_seconds=old_result['GPU_parent_seconds'],historical_stages=old_result['actual_stage_costs'],historical_CPU_seconds=old_result['CPU_review_seconds'],historical_CPU_bytes=old_result['CPU_fully_read_input_bytes'],historical_GPU_peak_allocated_bytes=read(OLD+'worker_result_v1.json')['CUDA_peak_allocated_bytes'],new_composite_GPU_time_memory_and_cost_unknown=True,
        proposed_shared_seconds=900,GPU_supervisor_seconds=660,independent_GPU_stop_seconds=680,CPU_seconds=180,CPU_latest_owner_second=860,cleanup_reserve_seconds=40,
        field_calls_per_network_cap=2400,new_full_parameter_maps=1,new_map_bytes=FILE_BYTES,CPU_full_files=21,CPU_full_input_bytes=21*FILE_BYTES,
        arithmetic_IO_only_reference_seconds=old_result['CPU_review_seconds']*21/68,no_new_completion_or_speedup_guarantee=True,authorization_issued=False))
    all_sources=list(dict.fromkeys([r['binding']['path'] for r in old['sources']]+list(texts)+[SOURCE,REVIEW,'assets/worker_platform_cache_e390_v1.py','assets/finalize_e400_composite_output_v1.py','assets/build_e400_composite_output_v1.py']))
    sources=[c.snapshot(path,budget) for path in all_sources]
    spec=dict(label=LABEL,metric='frozen_E400_output_seed_dot_committed',representation='fixed_detached_output_seed_linear_objective_not_nonlinear_scalar',normal_sha256=hashlib.sha256(q.tobytes()).hexdigest(),scalar_value=math.fsum(x*y for x,y in zip(q,anchor)))
    protocol=dict(old,status='PREPARED_ONE_E346_COMPOSITE_OUTPUT_VJP_CPU_ONLY',sources=sources,materials=materials,metric_specs=[spec],metric_order=[LABEL],VJP_order=[LABEL],VJP_retain_graph=[False],measured_cost_budget_binding=cost,selection_rule='Only J_theta(Y_E346)^T q using the fixed E400 admitted actual output seed; original reference/checkpoint/full live-history graph.',prospective_scope='Separately accepted one900sec full-network composite VJP plus CPU full21-file adjoint/information review and cleanup; no new parameter direction or point, solve, update, training, later batch or retry.',required_free_GPU_MiB=10240,required_free_host_bytes=16<<30,required_free_disk_bytes=16<<30,
        seed_binding=scope['output_cotangent_binding'],seed_review_binding=scope['independent_seed_review_binding'],actual_output_seed_adjoint_targets=targets,expected_nonlinear_composite_value_is_not_linear_seed_value=True,scientific_tolerance=0,adjoint_abs_tolerance=1e-10,adjoint_rel_tolerance=1e-7,all173_42_1440_upper_preserved=True,physical_preflight='E400_REAL_CPU_OUTPUT_SEED_ADMITTED_FUTURE_PARAMETER_GRAPH_AND_GPU_COST_UNMEASURED')
    for k in ('existing_current19_maps','existing_current19_metrics','normal_order','estimated_complete42_GPU_cost'):protocol.pop(k,None)
    pb=save('protocol_v1.json',protocol)
    plan=save('CPU_review_plan_v1.json',dict(status='FROZEN_ONE_NEW_MAP_AND_ORIGINAL20_FULL_COORDINATE_REVIEW',source_binding=c.snapshot(REVIEW,budget)['binding'],protocol_binding=pb,existing20_files=existing,current20_manifest_binding=c.snapshot(info_path,budget)['binding'],seed_binding=scope['output_cotangent_binding'],seed_review_binding=scope['independent_seed_review_binding'],CPU_seconds=180,CPU_RSS_bytes=2<<30,BLAS_threads=4,chunk_coordinates=262144,expected_parameter_coordinates=156042224,expected_full_files=21,expected_full_stream_bytes=21*FILE_BYTES,
        adjoint_abs_tolerance=1e-10,adjoint_rel_tolerance=1e-7,dot_abs_tolerance=1e-12,dot_rel_tolerance=1e-10,scientific_tolerance=0,no_new_parameter_direction_or_point=True))
    from assets.worker_platform_cache_e390_v1 import collect
    save('platform_metadata_v1.json',dict(actual_metadata=collect(),not_a_mock=True))
    for text in texts.values():ast.parse(text)
    b=save('prepared_review_v1.json',dict(status='PASS_E401_CPU_SEED_SOURCE_AND_COST_PREPARATION',protocol_binding=pb,CPU_plan_binding=plan,accepted_scope_binding=scope_b,real_admitted_output_seed_checked=True,original20_adjoint_targets_preserved=True,all20_large_map_original_identities_checked=True,large_map_full_SHAs_deferred_not_claimed=True,actual_reverse_primitive_and_export_restoration_unchanged=True,source_AST_compiled=True,no_model_or_mock_network_test=True,new_GPU_calls=0,new_model_calls=0,new_parameter_VJPs=0,new_updates=0,CPU_preparation_seconds=time.monotonic()-began))
    budget();c.framework_free();print(json.dumps(dict(status='PASS_E401_CPU_PREPARATION_GPU_NOT_STARTED',binding=b,seconds=time.monotonic()-began)),flush=True)
if __name__=='__main__':main()
