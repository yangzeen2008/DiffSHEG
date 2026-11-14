# -*- coding: utf-8 -*-
"""CPU-only actual historical response replay and four-phase pipeline readiness."""
from pathlib import Path
import ast,copy,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import common_anchor_runtime_e530_v1 as runtime
from assets import triplet_runtime_e524_v1 as old_runtime
from assets.finalize_e431_screen23_v1 import closed
from assets.build_e530_common_anchor_pipeline_v1 import build,RUNTIME,TARGET
p=runtime;c=p.c
NS=runtime.PREP;OUT=ROOT/NS;SOURCE='assets/prepare_e530_common_anchor_pipeline_v1.py'
PREV='logs/e529_common_anchor_direction00_adapter_20261020'
SCOPE=PREV+'/next_CPU_owned_two_case_JVP_pipeline_scope_v1.json'
read=p.read;verify=p.binding_check


def bind(path):return c.snapshot(path)['binding']


def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    c.require(len(raw)<24<<20,'Compact CPU preflight artifact')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)


def worker():
    c.framework_free();began=time.monotonic();plan=read(NS+'/CPU_plan_v1.json');token=read(NS+'/CPU_consumed_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E530_NONCE')==token['nonce'] and bind(NS+'/CPU_plan_v1.json')==token['plan_binding'],'Owned CPU replay identity')
    for b in plan['bindings']:verify(b)
    original=read(plan['original_plan_binding']['path']);forbidden={str((ROOT/x).resolve()).casefold() for x in original['blocked_parameter_paths']}
    def audit(event,args):
        c.require(event not in ('subprocess.Popen','socket.__new__'),'No CPU child/network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):c.require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in forbidden,'No checkpoint or parameter map reads')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(read(original['platform_binding']['path'])['actual_metadata'],c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        c.require(time.monotonic()-began<90 and peak<2<<30 and not torch.cuda.is_initialized() and not (OUT/'STOP.json').exists()
            and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU90s/2GiB/no model/no CUDA/STOP')
    def arrays(b):
        verify(b)
        with np.load(ROOT/b['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(read(original['original_runtime_protocol_binding']['path']),budget)
    from assets.case_response_e530_v1 import review
    from assets.saved_output_proxy_e433_v1 import validate_capture
    from assets.prepare_e528_two_case_contract_r2_v1 import project
    topology=read(original['physical_template_binding']['path']);physical=read(original['physical_plan_binding']['path'])
    bank=arrays(physical['inputs']['bank']['binding']);score={k:bank[k].copy() for k in ('aa_mean','aa_std','face_mean','face_std')}
    score['gt_normalized']=bank['gt_normalized'][:1,:64].copy()
    catalog=read(original['direction_catalog_binding']['path']);captured=arrays(catalog['directions'][0]['JVP_capture_binding'])
    primal={k[7:]:v for k,v in captured.items() if k.startswith('primal_')};validate_capture(np,captured,primal,c.require)
    old_arrays=arrays(physical['inputs']['arrays']['binding']);old_native=read(physical['inputs']['anchor_native']['binding']['path'])['profiles']['anchor_E346']
    case=project('HISTORICAL_SCOTT_E346_DIRECTION00_REPLAY_ONLY',topology,physical['inputs']['anchor_native']['binding'],catalog['directions'][0]['JVP_capture_binding'],'HISTORICAL_ONLY_NOT_E521')
    values=[row['base'] for row in topology['primitive_rows']];rules=read(plan['response_numeric_binding']['path'])
    result=review(np,torch,captured,score,case,topology,dict(native_guard_rows=topology['native173_original_direct_guards']),rules,old_native,values,budget,c.require)
    native_index={r['metric']:i for i,r in enumerate(topology['native173_original_direct_guards'])};errors=[];primitive_errors=[]
    for row in result['native_rows']:
        i=native_index[row['metric']]
        for name,key in (('plus','native_plus'),('minus','native_minus')):
            want=float(old_arrays[key][i,0]);got=row[name+'_derivative'];error=abs(got-want)
            c.require(error<=rules['slope_abs']+rules['slope_rel']*abs(want),'All346 historical signed native responses equal original direction0');errors.append(error)
    for i,row in enumerate(result['primitive_rows']):
        want=float(old_arrays['primitive_response'][i,0]);error=abs(row['plus_derivative']-want)
        c.require(error<=rules['slope_abs']+rules['slope_rel']*abs(want),'All5985 historical primitive responses equal original direction0');primitive_errors.append(error)
    for b in plan['bindings']:verify(b)
    budget();save('CPU_actual_historical_direction00_replay_v1.json',dict(status='PASS_REAL_HISTORICAL_DIRECTION00_CASE_RESPONSE_REPLAY',
        native_values=173,native_signed_responses=346,physical_primitive_responses=5985,physical_sides=11970,OR_alternatives=13680,
        maximum_native_response_error=max(errors),maximum_primitive_response_error=max(primitive_errors),
        original_numeric_rules_binding=plan['response_numeric_binding'],historical_anchor_not_relabelled_as_E521=True,
        both_Torch_output_geometry_and_independent_SO3_reviewed=True,CPU_output_geometry_dual_levels=1,
        new_network_AD_calls=0,new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak))


def owned(plan_binding):
    qpc,unused,closer,support=p.c.helpers();env=p.read('logs/e524_first_triplet_executor_20261020/worker_environment_contract_v1.json')
    jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding']);job=proc=construction=cleanup=None;errors=[];began=time.monotonic();nonce=uuid.uuid4().hex
    save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,plan_binding=plan_binding))
    def budget():
        p.c.require(time.monotonic()-began<110 and not (OUT/'STOP.json').exists(),'CPU owner110s/STOP')
        if job is not None:
            members=job.members();p.c.require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<2<<30,'One CPU child/2GiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as stdout,(OUT/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([p.c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--cpu-worker'],cwd=ROOT,
                env=dict(os.environ,**env['expected_CPU'],E530_NONCE=nonce,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        p.c.require(proc.returncode==0,'Actual CPU input/context worker completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    closed=bool(cleanup and p.closed(cleanup));save('CPU_owned_outcome_v1.json',dict(errors=errors,resources_closed=closed,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began))
    p.c.require(not errors and closed,'CPU preflight and original native resource closure')


def guard_worker(mode):
    c.framework_free();token=read(NS+'/'+mode+'_guard_token_v1.json')
    c.require(os.getppid()==token['parent_pid'] and os.environ.get('E530_NONCE')==token['nonce'],'Original real CPU guard child')
    verify(token['runtime_binding']);first=time.monotonic_ns();stop=OUT/(mode+'_STOP.json')
    remaining=runtime.deadline_check(token['descriptor'],stop)
    save(mode+'_guard_ready_v1.json',dict(shared_remaining_seconds=remaining,child_first_monotonic_ns=first,
        original_descriptor=token['descriptor'],frameworks_imported=False))
    try:
        while True:runtime.deadline_check(token['descriptor'],stop);time.sleep(.005)
    except RuntimeError as exc:
        expected='FIRST_TRIPLET_SHARED_STOP' if mode=='STOP' else 'FIRST_TRIPLET_SHARED_OWNER_DEADLINE'
        c.require(str(exc)==expected,'Exact production stop condition observed')
        save(mode+'_guard_result_v1.json',dict(status='PASS_REAL_CPU_PRODUCTION_GUARD',condition=str(exc),
            elapsed_child_seconds=(time.monotonic_ns()-first)/1e9,owner_descriptor_unchanged=True,
            new_GPU_calls=0,new_model_calls=0,guard_implementation='assets/common_anchor_runtime_e530_v1.py:deadline_check'))


def test_guard(mode):
    qpc,unused,closer,support=c.helpers();env=read(NS+'/worker_environment_contract_v1.json')
    jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding']);job=proc=construction=cleanup=None;errors=[]
    nonce=uuid.uuid4().hex;now=time.monotonic_ns();start=now if mode=='STOP' else now-2099*10**9
    descriptor=dict(clock='PYTHON39_WINDOWS_SHARED_MONOTONIC_NS',owner_start_ns=start,owner_deadline_ns=start+2100*10**9)
    save(mode+'_guard_token_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,descriptor=descriptor,
        runtime_binding=c.snapshot('assets/common_anchor_runtime_e530_v1.py')['binding'],
        short_deadline_test_uses_old_start_only_for_CPU_guard_acceptance=mode=='DEADLINE'))
    began=time.monotonic();triggered=False
    def budget():
        c.require(time.monotonic()-began<5,'CPU guard test5-second cap')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(r['rss_bytes'] for r in members.values())<256<<20,'Guard test oneCPU/256MiB')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/(mode+'_stdout.txt')).open('xb') as stdout,(OUT/(mode+'_stderr.txt')).open('xb') as stderr:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--guard-worker',mode],cwd=ROOT,
                env=dict(os.environ,E530_NONCE=nonce,CUDA_VISIBLE_DEVICES=''),stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:
                budget()
                if mode=='STOP' and not triggered and (OUT/(mode+'_guard_ready_v1.json')).exists():
                    save(mode+'_STOP.json',dict(reason='Real cross-process CPU STOP acceptance only'));triggered=True
                time.sleep(.01)
        c.require(proc.returncode==0,'Production guard stopped in actual child as expected')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    resources=bool(cleanup and closed(cleanup))
    if not resources:errors.append(dict(message='Guard test native cleanup incomplete'))
    out=save(mode+'_owned_outcome_v1.json',dict(errors=errors,owned_cleanup=cleanup,resources_closed=resources,seconds=time.monotonic()-began))
    c.require(not errors,'Production guard and actual original resource closure')
    return out



def main():
    c.framework_free();c.require(not OUT.exists() and not runtime.OUT.exists(),'Fresh CPU preflight and future run unconsumed');OUT.mkdir()
    scope=read(SCOPE)
    for b in scope['input_bindings']:verify(b)
    expected=build();c.require((ROOT/RUNTIME).read_text('utf8')==expected[0] and (ROOT/TARGET).read_text('utf8')==expected[1],'Sources exactly equal reviewed deterministic generation')
    prior=read(PREV+'/CPU_owned_outcome_v1.json');c.require(not prior['errors'] and closed(prior['owned_cleanup']),'Previous CPU resources closed')
    base=read(old_runtime.NS+'/execution_plan_v1.json');design=read(scope['input_bindings'][0]['path'])
    original_protocol=read(base['original_runtime_protocol_binding']['path']);physical=read(base['physical_plan_binding']['path'])
    old_design=read('logs/e502_existing_direction00_preparation_20261020/one_same_point_direction00_JVP_design_v1.json')
    numeric=old_design['response_numeric_binding'];verify(numeric)
    env=read('logs/e524_first_triplet_executor_20261020/worker_environment_contract_v1.json');save('worker_environment_contract_v1.json',env)
    paths=[SOURCE,RUNTIME,TARGET,'assets/build_e530_common_anchor_pipeline_v1.py','assets/case_response_e530_v1.py',
        'assets/common_anchor_direction00_e529_v1.py','assets/current_point_response_e474_v1.py','assets/saved_direction_protection_e383_v2.py',
        'assets/two_case_finite_gate_e528_v1.py','assets/fixed_triplet_state_e524_v1.py','assets/prepare_e528_two_case_contract_r2_v1.py']
    new=copy.deepcopy(base);new.update(status='PREPARED_TWO_CASE_SAME_E521_DIRECTION00_JVP_ONLY',
        case_specs=copy.deepcopy(design['case_specs']),joint_contract_binding=scope['input_bindings'][4],response_numeric_binding=numeric,
        original_Wayne_generation_binding=base['generation_inputs_binding'],normalized_direction0_digest=design['normalized_direction_named_digest'],
        owner_seconds=2100,phase_worker_seconds=runtime.WORK,phase_watchdog_seconds=runtime.WATCH,
        maximum_parameter_JVPs=2,maximum_new_parameter_points=0,new_unique_parameter_definitions=0,
        new_solver_calls=0,new_coefficients=0,optimizer_updates=0,automatic_retries=0,remaining_seven_cases_authorized=False,
        actual_GPU_runtime_exercised=False,CPU_review_seconds=120,final_cleanup_reserve_seconds=150)
    new['case_specs'][0]['generation_field_keys']=['mel','hubert','speaker','aa_mean','aa_std','face_mean','face_std']
    new['case_specs'][1]['generation_field_keys']=['audio','mel','hubert','speaker','aa_mean','aa_std','face_mean','face_std']
    allowed={s['fixed_primal_reference_binding']['path'] for s in new['case_specs']}
    forbidden=set(base['GPU_forbidden_scoring_and_old_outputs'])-allowed
    forbidden.update(s['scoring_only_inputs_binding']['path'] for s in new['case_specs'])
    forbidden.update([r['binding']['path'] for r in original_protocol['materials'] if r['role']=='bank'])
    forbidden.add('bvh_output/root_motion_validation/open_val_condition_bank_cpu_r2/bank/inputs.npz')
    new['GPU_forbidden_scoring_and_old_outputs']=sorted(forbidden)
    new['sources']=base['sources']+[c.snapshot(x) for x in paths]
    new['worker_bindings']=base['worker_bindings']+[bind(x) for x in paths]+[bind(NS+'/worker_environment_contract_v1.json'),scope['input_bindings'][0],scope['input_bindings'][4],numeric]
    for spec in new['case_specs']:
        for key in ('fixed_primal_reference_binding','generation_inputs_binding','scoring_only_inputs_binding','native_expression_context_binding'):
            verify(spec[key]);new['worker_bindings'].append(spec[key])
    new['worker_bindings']=list({b['path']:b for b in new['worker_bindings']}.values())
    pb=save('prepared_two_case_JVP_execution_plan_v1.json',new)
    catalog=read(base['direction_catalog_binding']['path'])
    cpu_bindings=scope['input_bindings']+[bind(SCOPE),pb,numeric]+[bind(x) for x in paths]
    cpu_bindings += [catalog['directions'][0]['JVP_capture_binding']]+[physical['inputs'][k]['binding'] for k in ('arrays','model','bank','anchor_native')]
    cp=save('CPU_plan_v1.json',dict(bindings=cpu_bindings,original_plan_binding=bind(old_runtime.NS+'/execution_plan_v1.json'),response_numeric_binding=numeric))
    owned(cp);test_guard('STOP');test_guard('DEADLINE')
    source=ast.parse((ROOT/TARGET).read_bytes());original=ast.parse((ROOT/'assets/execute_e525_first_cross_clip_triplet_v1.py').read_bytes())
    find=lambda tree,name:next(x for x in ast.walk(tree) if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name==name)
    for name in ('source_probe','Loader','Finder'):
        c.require(ast.dump(find(source,name))==ast.dump(find(original,name)),'Preserved original full-model source custody: '+name)
    c.require(runtime.ORDER==['Scott_GPU','Scott_CPU','Wayne_GPU','Wayne_CPU'] and sum(runtime.WATCH.values())+150==2070
        and sum(runtime.WORK.values())+150==1950,'Four serial original phases fit common2100 owner')
    save('CPU_pipeline_preflight_v1.json',dict(status='PASS_E530_FOUR_PHASE_SOURCES_REAL_CPU_REPLAY_AND_GUARDS',
        prepared_plan_binding=pb,actual_historical_replay_binding=bind(NS+'/CPU_actual_historical_direction00_replay_v1.json'),
        source_probe_loader_finder_AST_preserved=True,phase_order=runtime.ORDER,
        guard_outcome_bindings=[bind(NS+'/'+x+'_owned_outcome_v1.json') for x in ('STOP','DEADLINE')],
        actual_E521_JVP_operator_coverage=False,ready_pending_independent_final_readback=True,
        new_GPU_calls=0,new_parameter_JVPs=0,new_VJPs=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_E530_CPU_REPLAY_AND_GUARDS',new_GPU_calls=0,prepared_plan_binding=pb)))


if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:worker()
    elif len(sys.argv)==3 and sys.argv[1]=='--guard-worker':guard_worker(sys.argv[2])
    else:main()
