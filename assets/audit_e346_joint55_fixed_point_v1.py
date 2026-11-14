# -*- coding: utf-8 -*-
"""CPU native review of one fixed actual candidate, or saved-output preflight."""
from pathlib import Path
import ast,importlib.abc,importlib.machinery,importlib.util,json,os,subprocess,sys,time,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e346_joint55_fixed_point_v1 as p
SOURCE='assets/audit_e346_joint55_fixed_point_v1.py'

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
        descriptor=p.load('pipeline_deadline_v1.json')['descriptor'];begin=clock.sample();deadline=min(begin['tick']+120*begin['frequency_hz'],descriptor['owner_start_tick']+560*begin['frequency_hz']);o=p.load('actual_outcome_v1.json');w=p.load('worker_result_v1.json')
        p.require(o['status']==w['status']=='COMPLETE_ONE_JOINT55_FIXED_POINT_AND_ANCHOR_NO_COMMIT' and not o['errors'],'Actual fixed point completed')
        clean=o['owned_cleanup'];p.require(clean['job_empty'] and clean['job_close']['closed'] and not clean['failure_facts'] and o['result']['parent_popen_close']['physical_handle_closed'],'GPU Job/worker closed before fresh CPU')
        from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
        exit_fact=not_live(w)
        p.require(w['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),1600) and len(w['records'])==2 and w['full_archived_anchor_parity'] and w['state_hash_before']==w['state_hash_after'] and w['execution_hash_before']==w['execution_hash_after'] and w['original_parameter_and_buffer_objects_restored'] and w['optimizer_updates']==0,'Actual source restoration and exact anchor/candidate counts')
    def budget():
        p.require(time.monotonic()-started<(30 if preflight else 120) and not (p.OUT/'STOP.json').exists(),'CPU phase/STOP')
        if descriptor is not None:p.require(qpc.require_domain(descriptor,clock.sample())<deadline,'Original shared clock CPU560 deadline')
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
    with np.load(ROOT/mats['anchor_raw'],allow_pickle=False) as z:anchor=z['six_full_group_proposed_point'].copy()
    if preflight:
        with np.load(ROOT/mats['gate_preflight_raw'],allow_pickle=False) as z:candidate=z['restored_proposed_point'].copy()
    else:
        p.require(p.snapshot(w['raw_binding']['path'],full_budget)['binding']==w['raw_binding'],'Actual full raw-output SHA')
        with np.load(ROOT/w['raw_binding']['path'],allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
        p.require(len(raw)==26 and np.array_equal(raw['anchor_theta1_committed'],anchor),'Exact actual archived anchor parity')
        candidate=raw['fixed_candidate_committed'];consumed=next(x['binding'] for x in protocol['materials'] if x['role']=='fixed_total');export=p.read(mats['candidate_review']);p.require(w['consumed_candidate_binding']==consumed==export['candidate']['binding'],'Exactly the single CPU-readback-verified candidate consumed')
    from assets.fixed_point_gate_e342_v1 import evaluate
    result=evaluate(np,torch,bank,dict(anchor_theta1=anchor,fixed_candidate=candidate,baseline_B1=baseline),p.read(mats['quality_reference'])['metrics'],p.read(mats['quality_requirements']),p.read(mats['full_floors']),p.read(mats['native_intervals']),full_budget,p.require)
    full_budget()
    if not preflight:
        from assets.signed_response_review_e346_v1 import assess
        diagnostic=assess(np,result,p.read(mats['empirical_witness']),p.read(mats['calibration_contract']),p.read(mats['full_floors']),p.read(mats['previous_gate']),p.read(mats['older_metrics']))
        result['signed_response_diagnostic_binding']=p.save('signed_response_actual_vs_model_review_v1.json',diagnostic)
    if preflight:
        p.require(not result['full_finite_gate_accepted'] and result['passed_original173_metrics']<173 and result['passed_lower_floors']<1440,'Actual saved regressing candidate is correctly rejected by complete unchanged gates')
        result=dict(status='PASS_NATIVE_GATE_PREFLIGHT_ON_EXISTING_REAL_OUTPUTS',passed_original173_metrics=result['passed_original173_metrics'],passed_lower_floors=result['passed_lower_floors'],independent_amplitude_check_count=result['independent_amplitude_check_count'],full_finite_gate_accepted=False,not_the_new_fixed_candidate=True,new_GPU_calls=0,new_model_calls=0,CPU_seconds=time.monotonic()-started,CPU_peak_RSS_bytes=peak)
        binding=p.save('native_gate_preflight_v1.json',result)
    else:
        binding=p.save('native_metrics_and_full_gate_review_v1.json',result);result=dict(status=result['status'],full_gate_review_binding=binding,signed_response_diagnostic_binding=result['signed_response_diagnostic_binding'],original173_metrics_evaluated=True,full_floor_count=1440,passed_original173_metrics=result['passed_original173_metrics'],passed_original42_regions=result['passed_original42_regions'],passed_lower_floors=result['passed_lower_floors'],existential_upper_guard_passed=result['existential_upper_guard_passed'],full_finite_gate_accepted=result['full_finite_gate_accepted'],quality=result['quality'],raw_binding=w['raw_binding'],consumed_candidate_binding=w['consumed_candidate_binding'],original_worker_exit=exit_fact,original_GPU_resources_closed=True,source_state_and_objects_restored=True,actual_field_calls_per_network=1600,new_model_points=1,new_QP_solves=0,new_parameter_VJPs=0,new_updates=0,training_authorized=False,paper_files_edited=False,CPU_seconds=time.monotonic()-started,CPU_peak_RSS_bytes=peak);binding=p.save('author_review_v1.json',result)
    print(json.dumps(dict(status=result['status'],binding=binding,CPU_seconds=result['CPU_seconds'])),flush=True)

def prepare():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol);p.require(not (p.OUT/'run_consumed_v1.json').exists(),'Startup checks before actual GPU')
    for path in (p.SOURCE,SOURCE,'assets/fixed_point_gate_e342_v1.py','logs/run_e346_joint55_fixed_point_pipeline_20261018_v1.py'):ast.parse((ROOT/path).read_text('utf8'))
    text=(ROOT/p.SOURCE).read_text('utf8');tree=ast.parse(text);forbidden=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('step','backward','Adam','SGD','add_','grad')]
    p.require(not forbidden and 'model=CompleteReference(' in text and 'with torch.no_grad()' in text and "role='anchor_delta' if point=='anchor_theta1' else 'fixed_total'" in text,'Actual complete-reference no-grad inference, one fixed saved displacement, no solve or update')
    unused,unused,closer,unused=p.helpers();proc=None;closed=None
    try:
        with (p.OUT/'native_gate_preflight_stdout.txt').open('xb') as out,(p.OUT/'native_gate_preflight_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight-child'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=35)
        p.require(proc.returncode==0,'Native gate preflight on actual saved outputs')
    finally:
        if proc is not None:
            if proc.poll() is None:proc.kill();proc.wait(timeout=5)
            closed=closer.close_original_popen_handle(proc);p.require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'Original native CPU preflight handle closed')
    binding=p.save('prepared_review_v1.json',dict(status='PASS_FIXED_POINT_EXECUTOR_AND_NATIVE_CPU_GATES_PREPARED',CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],native_gate_preflight_binding=p.snapshot(p.NS+'/native_gate_preflight_v1.json')['binding'],original_CPU_preflight_handle_close=closed,no_backward_optimizer_or_solve=True,complete_reference_and_anchor_parity_required=True,all_original173_42_1440_gates_retained=True,GPU_started=False,new_model_points=0,fresh_GPU_host_disk_inventory_pending=True))
    print(json.dumps(dict(status='PASS_FIXED_POINT_STARTUP_CPU_GATES',binding=binding)),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--preflight-child']:review(True)
    elif sys.argv[1:]==['--run']:review(False)
