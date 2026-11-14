# -*- coding: utf-8 -*-
"""CPU native review of one fixed actual candidate, or saved-output preflight."""
from pathlib import Path
import ast,importlib.abc,importlib.machinery,importlib.util,json,os,subprocess,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e376_saved_anchor_fixed_point_v1 as p
SOURCE='assets/audit_e376_saved_anchor_fixed_point_v1.py'

def physical_leaves(protocol,budget):
    rows={x['binding']['path']:x for x in protocol['sources']};leaves={}
    selected=('utils/rollout_objectives.py','utils/deployment_contract.py','datasets/rotation_converter.py','datasets/beat_bvh_layout.py')
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh original physical-conversion package');m=types.ModuleType(package);m.__package__=package;m.__path__=[];m.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=m
    for path in selected:p.require(path in rows,'Original physical leaf bound');leaves[path[:-3].replace('/','.')]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,m):
            path=leaves[m.__name__];p.verify(rows[path],budget);m.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),m.__file__,'exec'),m.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            p.require(name in leaves and target is None,'Only actual frozen physical conversion leaves');return importlib.util.spec_from_file_location(name,str(ROOT/leaves[name]),loader=Loader())
    sys.meta_path.insert(0,Finder())

def review(preflight=False):
    p.common.framework_free();started=time.monotonic();protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json');qpc,unused,unused,unused=p.helpers();clock=qpc.clock_module().NativeQPC();descriptor=None;w=None;exit_fact=None
    if not preflight:
        descriptor=p.load('pipeline_deadline_v1.json')['descriptor'];begin=clock.sample();deadline=min(begin['tick']+80*begin['frequency_hz'],descriptor['owner_start_tick']+580*begin['frequency_hz']);o=p.load('actual_outcome_v1.json');w=p.load('worker_result_v1.json')
        p.require(o['status']==w['status']=='COMPLETE_ONE_E376_FIXED_POINT_REUSING_VERIFIED_E346_NO_COMMIT' and not o['errors'],'Actual fixed point completed')
        clean=o['owned_cleanup'];p.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'GPU Job/worker closed before fresh CPU')
        from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
        exit_fact=not_live(w)
        p.require(w['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800) and len(w['records'])==1 and w['verified_archived_anchor_reused'] and not w['full_archived_anchor_parity'] and w['prior_anchor_parity_binding']==protocol['prior_anchor_parity_binding'] and w['durable_capture_before_post_hash'] and w['state_hash_before']==w['state_hash_after'] and w['execution_hash_before']==w['execution_hash_after'] and w['original_parameter_and_buffer_objects_restored'] and w['optimizer_updates']==0,'Actual source restoration and exact anchor/candidate counts')
    def budget():
        p.require(time.monotonic()-started<(30 if preflight else 80) and not (p.OUT/'STOP.json').exists(),'CPU phase/STOP')
        if descriptor is not None:p.require(qpc.require_domain(descriptor,clock.sample())<deadline,'Original shared clock CPU580 deadline')
    budget()
    for row in protocol['sources']+protocol['protected']:p.verify(row,budget)
    # Full material files are SHA-checked in the GPU worker and CPU exporter;
    # review only needs small immutable inputs and those durable receipts.
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']),budget)
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Consumed large source identity unchanged')
    p.require(p.snapshot(SOURCE)['binding']==plan['source_binding'] and p.snapshot(p.NS+'/protocol_v1.json')['binding']==plan['protocol_binding'],'Frozen native reviewer/protocol')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,torch,psutil
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def full_budget():
        nonlocal peak
        budget();peak=max(peak,proc.memory_info().rss);p.require(peak<plan['CPU_RSS_bytes'] and not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU2GiB, no model or CUDA initialization')
    physical_leaves(protocol,full_budget);mats={x['role']:x['binding']['path'] for x in protocol['materials']}
    with np.load(ROOT/mats['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/mats['raw_B1'],allow_pickle=False) as z:baseline=z['ordinary_B1'].copy()
    with np.load(ROOT/mats['anchor_raw'],allow_pickle=False) as z:anchor=z['fixed_candidate_committed'].copy()
    if preflight:
        candidate=anchor.copy()
    else:
        p.require(p.snapshot(w['raw_binding']['path'],full_budget)['binding']==w['raw_binding'],'Actual full raw-output SHA')
        with np.load(ROOT/w['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
        with np.load(ROOT/mats['anchor_raw'],allow_pickle=False) as z:archived_full={k:z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
        p.require(len(raw)==len(archived_full)==13 and set(raw)==set(archived_full) and all(np.isfinite(v).all() for v in raw.values()) and all(raw[k].shape==v.shape for k,v in archived_full.items()),'All13 complete finite candidate arrays, with exact archived coordinate layout')
        parity=p.read(mats['prior_anchor_parity']);p.require(p.snapshot(mats['prior_anchor_parity'])['binding']==protocol['prior_anchor_parity_binding'] and parity['point']=='anchor_E346' and parity['temporary_point_state_hash']==protocol['temporary_anchor_hash'] and parity['original_source_restored'] and parity['original_objects_restored'],'Explicit exact prior E346 full-array parity reused; no fresh anchor rollout claimed')
        p.require(p.load('candidate_output_capture_v1.json')['raw_binding']==w['raw_binding'],'Pre-postcheck durable capture bytes are exactly the completed worker outputs')
        candidate=raw['fixed_candidate_committed'];consumed=next(x['binding'] for x in protocol['materials'] if x['role']=='fixed_total');export=p.read(mats['candidate_review']);p.require(w['consumed_candidate_binding']==consumed==export['candidate']['binding'],'Exactly the single CPU-readback-verified candidate consumed')
        p.require([r['temporary_point_state_hash'] for r in w['records']]==[protocol['candidate_state_hash']]
            and export['unique_candidate_state_hash']==protocol['candidate_state_hash'],'Exactly immutable E374 candidate state; verified saved E346 anchor reused')
    from assets.current28_native_gate_e375_v1 import evaluate
    result=evaluate(np,torch,bank,dict(anchor_E346=anchor,fixed_candidate=candidate,baseline_B1=baseline),p.read(mats['quality_reference'])['metrics'],p.read(mats['quality_requirements']),p.read(mats['full_floors']),p.read(mats['native_intervals']),p.read(mats['finite_contract']),p.read(mats['quality_coverage']),full_budget,p.require)
    full_budget()
    if not preflight:
        result['fixed28_actual_vs_linear_rows']=[dict(metric=row['metric'],
            E346_native_value=result['profiles']['anchor_E346'][row['metric']],
            linear_prediction=row['effective_first_order_native_prediction'],
            actual_value=result['profiles']['fixed_candidate'][row['metric']],
            actual_minus_linear=result['profiles']['fixed_candidate'][row['metric']]-row['effective_first_order_native_prediction'],
            used_for_acceptance=False) for row in export['effective_first_order_predictions']]
        p.require(len(result['fixed28_actual_vs_linear_rows'])==28,'All28 fixed local predictions contrasted with actual native outputs')
    if preflight:
        p.require(not result['full_finite_gate_accepted'] and result['passed_original173_metrics']==147 and result['passed_original42_regions']==41 and result['passed_lower_floors']==1440 and result['existential_upper_guard_passed'] and not result['every_numeric_worsening_even_below_cap'],'Exact actual E346 replay reproduces147/173,41/42,1440floors and upper; no false improvement')
        result=dict(status='PASS_NATIVE_GATE_PREFLIGHT_ON_EXISTING_REAL_OUTPUTS',passed_original173_metrics=result['passed_original173_metrics'],passed_lower_floors=result['passed_lower_floors'],passed_original42_regions=result['passed_original42_regions'],existential_upper_guard_passed=result['existential_upper_guard_passed'],all147_passing_guards_evaluated=True,canonical42_direct_native_errors=True,independent_amplitude_check_count=result['independent_amplitude_check_count'],full_finite_gate_accepted=False,not_the_new_fixed_candidate=True,new_GPU_calls=0,new_model_calls=0,CPU_seconds=time.monotonic()-started,CPU_peak_RSS_bytes=peak)
        binding=p.save('native_gate_preflight_v1.json',result)
    else:
        binding=p.save('native_metrics_and_full_gate_review_v1.json',result);result=dict(status=result['status'],full_gate_review_binding=binding,all147_passing_guards_evaluated=result['all147_current_passing_metrics_evaluated'],numeric_passing_guard_worsenings=len(result['every_numeric_worsening_even_below_cap']),new_failure_count=len(result['new_failed_previously_passing_guards']),canonical42_direct_native_errors=True,original173_metrics_evaluated=True,full_floor_count=1440,passed_original173_metrics=result['passed_original173_metrics'],passed_original42_regions=result['passed_original42_regions'],passed_lower_floors=result['passed_lower_floors'],existential_upper_guard_passed=result['existential_upper_guard_passed'],full_finite_gate_accepted=result['full_finite_gate_accepted'],quality=result['quality'],raw_binding=w['raw_binding'],consumed_candidate_binding=w['consumed_candidate_binding'],original_worker_exit=exit_fact,original_GPU_resources_closed=True,source_state_and_objects_restored=True,actual_field_calls_per_network=800,verified_archived_anchor_reused=True,fresh_anchor_forward=False,new_model_points=1,new_QP_solves=0,new_parameter_VJPs=0,new_updates=0,training_authorized=False,paper_files_edited=False,CPU_seconds=time.monotonic()-started,CPU_peak_RSS_bytes=peak);binding=p.save('author_review_v1.json',result)
    print(json.dumps(dict(status=result['status'],binding=binding,CPU_seconds=result['CPU_seconds'])),flush=True)

def prepare():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol);p.require(not (p.OUT/'run_consumed_v1.json').exists(),'Startup before actual GPU')
    for path in (p.SOURCE,SOURCE,'assets/current28_native_gate_e375_v1.py','logs/run_e376_saved_anchor_fixed_point_pipeline_20261018_v1.py'):ast.parse((ROOT/path).read_text('utf8'))
    text=(ROOT/p.SOURCE).read_text('utf8');tree=ast.parse(text)
    forbidden=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('step','backward','Adam','SGD','add_','grad')]
    p.require(not forbidden and 'model=CompleteReference(' in text and 'with torch.no_grad()' in text and "role='fixed_total'" in text and text.index("save('candidate_output_capture_v1.json'")<text.index("require(digest(model.state_dict())==point_hash"),'Actual no-grad complete source, one fixed displacement, no solve/update')
    unused,jobs,closer,support=p.helpers();proc=None;job=None;construction=None;cleanup=None;errors=[];began=time.monotonic()
    def guard():
        p.require(time.monotonic()-began<35,'CPU preflight35sec total')
        if job is not None:
            members=job.members();p.require(len(members)<=1 and sum(x['rss_bytes'] for x in members.values())<2<<30,'Original CPU preflight one child/2GiB')
    try:
        try:job=jobs.create_owned_job(check=guard)
        except BaseException as exc:construction=exc;raise
        with (p.OUT/'native_gate_preflight_stdout.txt').open('xb') as out,(p.OUT/'native_gate_preflight_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight-child'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:guard();time.sleep(.1)
        p.require(proc.returncode==0,'Native complete gate replay on actual saved E346')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,type=type(exc).__name__,message=str(exc))))
    p.require(not errors and cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'],'Owned native CPU preflight passed; original Job/handle closed: '+str(errors))
    binding=p.save('prepared_review_v1.json',dict(status='PASS_FIXED_POINT_EXECUTOR_AND_NATIVE_CPU_GATES_PREPARED',CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],native_gate_preflight_binding=p.snapshot(p.NS+'/native_gate_preflight_v1.json')['binding'],original_CPU_preflight_handle_close=cleanup['popen_close'],original_CPU_preflight_owned_cleanup=cleanup,no_backward_optimizer_or_solve=True,complete_reference_and_prior_anchor_parity_required=True,durable_capture_before_post_hash=True,one_candidate_forward_only=True,all_original173_42_1440_gates_retained=True,all147_passing_guards_retained=True,canonical42_use_direct_native_errors=True,GPU_started=False,new_model_points=0,fresh_GPU_host_disk_inventory_pending=True))
    print(json.dumps(dict(status='PASS_E375_STARTUP_CPU_GATES',binding=binding)),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--preflight-child']:review(True)
    elif sys.argv[1:]==['--run']:review(False)
