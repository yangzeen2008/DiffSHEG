"""Third five original-order directions: CPU contract/preflight and future owned batch.

The proven one-column collectors run in separate fresh processes. The original
600s per-column clock is a subordinate ceiling: the independent batch owner
hard-stops each entire column after240s and the entire batch after900s, including
all setup, hashing, CPU review, cleanup and receipts. No cached model reuse.
"""
from pathlib import Path
import ast,json,math,os,subprocess,sys,time,uuid
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e389_direction_v2 as p
SOURCE='assets/batch_e389_third_directions_v2.py'
SCOPE='ONE_E389_DIRECTIONS_11_15_LOCAL_GPU_CPU_900_SECONDS'
INDICES=(11,12,13,14,15)


def budget_files():return sum(f.stat().st_size for f in p.OUT.rglob('*') if f.is_file())
def case_path(index,name):return p.BATCH_NS+'/direction_'+str(index).zfill(2)+'/'+name
def case_save(index,name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    path=ROOT/case_path(index,name)
    with path.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return p.snapshot(str(path))['binding']
def no_actual_case():
    p.require(not any((p.OUT/name).exists() for name in ('user_authorization_v1.json','batch_deadline_v1.json','batch_consumed_v1.json')),
        'CPU preparation has no actual batch authority')
    for index in INDICES:
        p.require(not any((ROOT/case_path(index,n)).exists() for n in ('user_authorization_v1.json','pipeline_deadline_v1.json',
            'run_consumed_v1.json','request_v1.json','worker_result_v1.json','direction_primal_and_tangent_v1.npz')),'All five model cases unconsumed')


def prepare():
    p.common.framework_free();p.require(p.DIRECTION_INDEX is None and not p.OUT.exists(),'Fresh third-batch preparation')
    previous='logs/e380_one_direction_preparation_20261018_v3/'
    old=p.read(previous+'protocol_v1.json');need_path='logs/e383_saved_direction_protection_20261018_v2/next_CPU_remaining_direction_acquisition_contract_requirements_v1.json'
    stopped=p.read('logs/e386_second_direction_batch_20261018/actual_stop_and_exit_review_v1.json');p.require(stopped['root_cause_not_proven'] and stopped['all_three_original_Jobs_empty_and_closed'],'Original stop remains stopped, no guessed root cause')
    need=p.read(need_path);p.require(need['remaining_direction_indices']==list(range(1,20)) and need['new_GPU_case_requires_separate_human_acceptance'],'CPU-only remaining19 contract scope')
    prior_path='logs/e386_second_direction_batch_20261018_v2/actual_execution_result_20261018_v1.json'
    prior=p.read(prior_path)
    p.require(prior['status']=='PASS_E388_FIVE_REAL_DIRECTIONS_AND_FULL_PROTECTION_ADMITTED'
        and prior['accepted_new_direction_indices']==[6,7,8,9,10] and prior['current_projected_direction_coverage']=='11/20'
        and prior['remaining_unknown_columns']==9 and not prior['actual_batch_errors'] and not prior['root_errors'],
        'Accepted closed second batch, not a stale or incomplete prefix')
    delivery=p.read('logs/e386_second_direction_batch_20261018_v2/actual_execution_post_delivery_checks_v1.json')
    p.require(delivery['actual_summary_binding']==p.snapshot(prior_path)['binding'], 'Second-batch independent admission receipt')
    p.require(p.snapshot(prior['native_projected_matrix_binding']['path'])['binding']==prior['native_projected_matrix_binding'],
        'Original accepted eleven-column matrix unchanged')
    manifest_path=next(r['binding']['path'] for r in old['materials'] if r['role']=='manifest');manifest=p.read(manifest_path)
    original_maps=p.read('logs/e374_current28_candidate_20261018/materialization_plan_v1.json')['big_files'][:20]
    p.require([r['binding'] for r in original_maps]==[r['binding'] for r in manifest['current20_maps']],'Immutable original20 map order')
    files=[SOURCE,p.SOURCE,p.REVIEW,p.START,p.COORD,'assets/prepare_e386_second_direction_sources_v1.py','assets/prepare_e387_resource_observation_v1.py','assets/prepare_e389_third_direction_sources_v1.py','assets/prepare_e390_third_cache_sources_v1.py','assets/worker_platform_cache_e390_v1.py',__import__('platform').__file__,'assets/one_direction_data_e384_v1.py','assets/column_protection_e389_v2.py',
        'assets/saved_direction_protection_e383_v2.py','assets/audit_e376_saved_anchor_fixed_point_v1.py','assets/experimental_rollout_pair_quality_v1.py']
    sources={r['binding']['path']:r for r in old['sources']}
    for path in files:ast.parse((ROOT/path).read_bytes());sources[path]=p.snapshot(path)
    sources=list(sources.values())
    for row in sources+old['protected']:p.verify(row)
    for row in original_maps:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original20 fully reviewed map identities unchanged; no unselected full-map reread')
    new_inputs={
        'protection_contract':'logs/e378_proposal_protection_20261018_v2/prospective_output_protection_contract_v1.json',
        'protection_aliases':'logs/e378_proposal_protection_20261018_v2/two_saved_case_expression_review_v1.json',
        'protection_numeric_plan':'logs/e383_saved_direction_protection_20261018_v2/CPU_plan_v1.json',
        'prior_batch_result':prior_path,
        'prior_third_actual_stop':'logs/e389_third_direction_batch_20261018/actual_stop_and_exit_review_v1.json',
        'prior_actual_resource_stop':'logs/e386_second_direction_batch_20261018/actual_stop_and_exit_review_v1.json',
        'prior_projected_columns':prior['native_projected_matrix_binding']['path'],
        'prior_batch_admission':'logs/e386_second_direction_batch_20261018_v2/actual_execution_post_delivery_checks_v1.json'}
    additional=[dict(role=k,**p.snapshot(v)) for k,v in new_inputs.items()]
    selected=[]
    for i in INDICES:
        selected.append(dict(index=i,metric=manifest['current28_metrics'][i],input=p.clean_row(original_maps[i]),
            named_digest=manifest['current20_maps'][i]['named_digest'],raw_squared_norm=manifest['current20_Gram'][i][i],
            raw_norm=math.sqrt(manifest['current20_Gram'][i][i])))
    first=p.read(previous+'actual_execution_result_20261018_v1.json')
    p.OUT.mkdir()
    protocol=dict(status='CPU_PREPARED_THIRD5_OF_REMAINING9_NO_GPU_AUTHORITY',scope=SCOPE,sources=sources,protected=old['protected'],
        requirements_binding=p.snapshot(need_path)['binding'],manifest_binding=p.snapshot(manifest_path)['binding'],
        first_real_case_binding=p.snapshot(previous+'actual_execution_result_20261018_v1.json')['binding'],
        accepted_initial_direction_index=0,accepted_previous_direction_indices=list(range(11)),
        original_direction_order_start_index=11,current_projected_direction_coverage='11/20',remaining_unknown_columns=9,
        prior_batch_binding=p.snapshot(prior_path)['binding'],prior_native_projected_matrix_binding=prior['native_projected_matrix_binding'],
        observed_previous_batch_seconds=prior['batch_total_seconds'],
        observed_previous_column_seconds=[r['whole_column_seconds'] for r in prior['accepted_columns']],
        previous_batch_observations_not_third_batch_guarantee=True,
        direction_indices=list(INDICES),selected_directions=selected,
        schedule=[dict(indices=list(x),status='COMPLETED_PREVIOUS_BATCH' if n<2 else 'PREPARED_THIRD_BATCH_ONLY' if n==2 else 'REGISTERED_NOT_IMPLEMENTED_OR_AUTHORIZED')
            for n,x in enumerate(((1,2,3,4,5),(6,7,8,9,10),(11,12,13,14,15),(16,17,18,19)))],
        batch_owner_seconds=900,column_total_cap_seconds=240,cleanup_and_receipt_reserve_seconds=20,
        latest_new_column_start_owner_second=640,maximum_parallel_GPU_workers=1,maximum_owned_processes=6,
        host_RSS_bytes=8<<30,CUDA_allocated_bytes=10<<30,CPU_RSS_bytes=2<<30,subcase_output_bytes=32<<20,batch_output_bytes=192<<20,
        subcase_original_clock_ceiling_seconds=600,subcase600_never_extends_outer240_or_batch900=True,
        minimum_free_GPU_MiB=10240,minimum_free_host_bytes=16<<30,minimum_free_disk_bytes=2<<30,
        total_complete_model_trajectories=5,fields_per_direction_per_network=800,maximum_total_fields_per_network=4000,
        independent_adjoint_checks=5*28,exact_primal_array_checks=5*13,live_internal_history_checks=5*3,
        native_directional_rows=5*173,canonical42_rows=5*42,transition_energy_rows=5*2773,
        raw_face_coordinate_rows=5*3060,original_floor_rows=5*1440,existential_obligations=5*7,
        minimum_selected_direction_SHA_input_bytes=5*156042224*8,committed_response_matrix_bytes=5*60*192*8,
        observed_single_case=dict(total_seconds=first['total_case_seconds'],GPU_parent_seconds=first['GPU_parent_seconds'],
            adapter_capture_and_restore_seconds=first['adapter_capture_and_restoration_phase_seconds'],
            CUDA_peak_allocated_bytes=first['CUDA_peak_allocated_bytes']),
        observation_is_not_multicolumn_timing_or_memory_guarantee=True,no_model_cache_or_state_reuse_between_directions=True,
        new_GPU_authorization_required=True,automatic_retries=0,automatic_following_batches=False,
        incomplete_columns_never_admitted=True,accepted_prefix_on_stop_requires_independent_exit_and_original_resource_review=True,
        numerical_and_scientific_caps_unchanged=True,no_sign_coefficient_weight_margin_or_radius_selected=True,
        new_parameter_points=0,new_parameter_VJPs=0,new_solves=0,new_updates=0,training_authorized=False,sealed_holdout_authorized=False)
    pb=p.save('batch_protocol_v1.json',protocol);case_rows=[]
    for selection in selected:
        i=selection['index'];(ROOT/case_path(i,'protocol_v1.json')).parent.mkdir()
        materials=[r for r in old['materials'] if r['role']!='direction']+[dict(role='direction',**selection['input'])]+additional
        cp=dict(old,status='PREPARED_E389_ONE_FIXED_DIRECTION_WITHIN_OUTER_BATCH',sources=sources,materials=materials,
            direction_index=i,direction_metric=selection['metric'],direction_raw_squared_norm=selection['raw_squared_norm'],
            direction_raw_norm=selection['raw_norm'],direction_named_digest=selection['named_digest'],
            containing_batch_protocol_binding=pb,outer_column_total_cap_seconds=240,outer_batch_total_cap_seconds=900,
            outer_watchdog_limits_override_internal600_ceiling=True,
            selection_rule='Original manifest index only, no gradient-norm/data/sign ranking',
            prospective_scope='Exactly one fixed original direction inside separately accepted third-five batch. Original single-column lifecycle retained under independent stricter240s whole-column and900s whole-batch watchdog; all28 adjoints plus full173/atomic protection review required before next column. No model reuse, new parameter point or solve.')
        b=case_save(i,'protocol_v1.json',cp)
        cpu=case_save(i,'CPU_review_plan_v1.json',dict(source_binding=p.snapshot(p.REVIEW)['binding'],protocol_binding=b,
            CPU_seconds=80,CPU_RSS_bytes=2<<30,latest_owner_second=580,outer240_whole_column_and900_batch_are_earlier_authority=True,
            review='All13 raw primals, three live histories,28 indexed adjoints/Decimal60,173 native/2773 energy/3060 face/1440 floors/7OR and independent SO3 formulas',training_authorized=False))
        case_rows.append(dict(index=i,protocol_binding=b,CPU_plan_binding=cpu))
    p.save('case_binding_index_v1.json',dict(batch_protocol_binding=pb,cases=case_rows))
    p.save('CPU_preflight_plan_v1.json',dict(sources=sources,protected=old['protected'],worker_seconds=120,parent_seconds=150,
        CPU_RSS_bytes=2<<30,output_bytes=192<<20,inputs=[dict(role=r['role'],**p.clean_row(r)) for r in old['materials'] if r['role']!='direction']+additional,
        prior_real_capture_binding=first['actual_raw_capture_binding'],batch_protocol_binding=pb,
        scope='Full-SHA stream third five selected real maps once and original anchor once, verify all552 names/norms; hash remaining runtime inputs including E9 checkpoint; review original560 expected adjoints and indexed-column lookup using accepted actual capture0 and previous batch captures6 through10; verify every admitted original projected-column report SHA. Review extended protection hooks by frozen source/API contract, no fake new direction outputs, no network/CUDA/CPU AD execution.'))
    print(json.dumps(dict(status=protocol['status'],binding=pb,directions=list(INDICES),GPU_started=False)),flush=True)


def preflight_worker():
    p.common.framework_free();began=time.monotonic();plan=p.load('CPU_preflight_plan_v1.json');token=p.load('CPU_preflight_consumed_v1.json')
    p.require(os.getppid()==token['parent_pid'] and os.environ.get('E389_CPU_NONCE')==token['nonce'],'Original owned batch CPU reviewer')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    from assets.worker_platform_cache_e390_v1 import install
    install(p.load('CPU_preflight_platform_metadata_v1.json')['actual_metadata'],p.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,torch,psutil
    from decimal import Decimal,localcontext
    from assets.one_direction_data_e384_v1 import stream,archived_normal_review,review_capture
    torch.set_num_threads(1);proc=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,proc.memory_info().rss)
        p.require(time.monotonic()-began<120 and peak<2<<30 and not (p.OUT/'STOP.json').exists(),'CPU120sec/2GiB/STOP')
        p.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','datasets','trainers') for n in sys.modules),'No model/physical-network/dataset imports or CUDA')
    protocol=p.load('batch_protocol_v1.json');cases=p.load('case_binding_index_v1.json')['cases']
    for row in plan['sources']+plan['protected']:p.verify(row,budget)
    inputs={r['role']:r for r in plan['inputs']}
    for row in plan['inputs']:
        if row['role']!='anchor_delta':p.verify(p.clean_row(row),budget)
    get=lambda role:p.read(inputs[role]['binding']['path'])
    manifest=get('manifest');spec=get('normal_spec');layout=manifest['named_layout']
    anchor=stream(inputs['anchor_delta'],layout,np,ROOT,p.common,budget)
    checked=[]
    for selection in protocol['selected_directions']:
        fact=stream(selection['input'],layout,np,ROOT,p.common,budget,named_digest=selection['named_digest'])
        p.require(math.isclose(fact['squared_norm'],selection['raw_squared_norm'],rel_tol=1e-10,abs_tol=1e-12), 'Selected real named direction norm')
        checked.append(dict(index=selection['index'],input_review=fact))
    with np.load(ROOT/inputs['normals']['binding']['path'],allow_pickle=False) as z:normals=z['normals'].copy()
    coeff=archived_normal_review(np,normals,spec,p.require)
    with localcontext() as ctx:
        ctx.prec=60;D=Decimal.from_float;H=[[D(float(v)) for v in row] for row in manifest['current20_Gram']]
        for k in range(28):
            budget()
            for i in range(20):
                want=D(float(spec['expected_native_adjoint_response'][k][i]))
                got=sum((D(float(coeff[k,j]))*H[j][i] for j in range(20)),Decimal(0))/D(float(spec['unit_direction_norms'][i]))
                p.require(abs(got-want)<=Decimal('1e-10')+Decimal('1e-12')*abs(want),'All560 expected matrix entries independently reviewed, not observations')
    with np.load(ROOT/plan['prior_real_capture_binding']['path'],allow_pickle=False) as z:captured={k:z[k].copy() for k in z.files}
    with np.load(ROOT/inputs['anchor_raw']['binding']['path'],allow_pickle=False) as z:archive={k:z[k].copy() for k in z.files}
    previous=p.read('logs/e380_one_direction_preparation_20261018_v3/protocol_v1.json')
    # Validate the generalized reader on actual index0 evidence, never pretend it is a new column.
    existing=review_capture(np,captured,archive,normals,spec,previous,budget,p.require,direction_index=0)
    prior_actual=get('prior_batch_result');accepted_reader_checks=[]
    for admitted in prior_actual['accepted_columns']:
        budget();i=admitted['index'];cp=p.read('logs/e386_second_direction_batch_20261018_v2/direction_'+str(i).zfill(2)+'/protocol_v1.json')
        p.require(p.snapshot(admitted['capture_binding']['path'],budget)['binding']==admitted['capture_binding'], 'Prior accepted real capture SHA')
        with np.load(ROOT/admitted['capture_binding']['path'],allow_pickle=False) as z:old_capture={k:z[k].copy() for k in z.files}
        r=review_capture(np,old_capture,archive,normals,spec,cp,budget,p.require,direction_index=i)
        p.require(r['adjoints_passed']==28 and r['primal_arrays_exact']==13 and r['internal_history_tangents_checked']==3, 'Previous second-batch actual captures remain correctly indexed')
        accepted_reader_checks.append(dict(index=i,adjoints_passed=28,primal_arrays_exact=13,internal_history_tangents_checked=3))
    prior_matrix=get('prior_projected_columns')
    p.require(prior_matrix['direction_indices']==list(range(11)), 'All eleven accepted original indices retained')
    prior_report_checks=[]
    for column in prior_matrix['original_column_reports']:
        budget();bound=column['binding']
        p.require(p.snapshot(bound['path'],budget)['binding']==bound,'Original accepted protection-column full SHA')
        old_report=p.read(bound['path'])
        p.require([r['metric'] for r in old_report['native_rows']]==prior_matrix['metric_order']
            and len(old_report['native_rows'])==173,'Exact native metric order in each prior admitted report')
        prior_report_checks.append(dict(index=column['index'],binding=bound))
    ast_rows=[]
    for path in (p.SOURCE,p.REVIEW,p.START,p.COORD,SOURCE,'assets/one_direction_data_e384_v1.py','assets/column_protection_e389_v2.py'):
        tree=ast.parse((ROOT/path).read_bytes());ast_rows.append(path)
        p.require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','grad','Adam','SGD','step') for n in ast.walk(tree)), 'No reverse-mode/new solver/update calls')
    code=(ROOT/'assets/one_direction_data_e384_v1.py').read_text('utf8')
    p.require("[:,direction_index]" in code,'Every future indexed adjoint column uses its fixed index, not the first column')
    for c in cases:
        b=c['protocol_binding'];p.require(p.snapshot(b['path'])['binding']==b,'Frozen case protocol binding')
        cp=p.read(b['path']);idx=c['index'];selection=protocol['selected_directions'][idx-INDICES[0]]
        p.require(cp['direction_index']==idx and cp['direction_raw_norm']==spec['unit_direction_norms'][idx]
            and cp['direction_metric']==manifest['current28_metrics'][idx]
            and next(r['binding'] for r in cp['materials'] if r['role']=='direction')==selection['input']['binding'], 'Every selected index/name/norm/map aligned')
    budget();b=p.save('CPU_preflight_review_v1.json',dict(status='PASS_E389_THIRD5_REAL_INPUT_CONTRACT_CPU_ONLY',
        CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,selected_input_reviews=checked,anchor_input_review=anchor,
        all_selected_input_SHAs_names_norms_verified=True,all_original560_expectations_reviewed=True,
        generalized_reader_reproduces_actual_index0=existing['adjoints_passed']==28,
        future_indexed_output_columns_observed=0,accepted_prior11_report_checks=prior_report_checks,accepted_previous_batch_indexed_reader_checks=accepted_reader_checks,extended_protection_hook_source_bindings_reviewed=True,
        parsed_sources=ast_rows,new_GPU_calls=0,new_model_calls=0,new_CPU_AD_operations=0,new_parameter_points=0,new_updates=0))
    print(json.dumps(dict(status='PASS_E389_THIRD5_REAL_INPUT_CONTRACT_CPU_ONLY',binding=b)),flush=True)


def preflight():
    p.common.framework_free();no_actual_case();p.require(not (p.OUT/'CPU_preflight_consumed_v1.json').exists(),'One batch CPU preflight')
    nonce=uuid.uuid4().hex;p.save('CPU_preflight_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,automatic_retries=0))
    unused,jobs,closer,support=p.helpers();job=proc=cleanup=construction=None;errors=[];began=time.monotonic()
    def budget():
        p.require(time.monotonic()-began<150 and not (p.OUT/'STOP.json').exists(),'CPU parent150sec/STOP')
        if job is not None:
            members=job.members();p.require(len(members)<=1 and sum(r['rss_bytes'] for r in members.values())<2<<30,'CPU child count/RSS: '+json.dumps(members))
    try:
        from assets.worker_platform_cache_e390_v1 import collect
        p.save('CPU_preflight_platform_metadata_v1.json',dict(actual_metadata=collect()))
        budget()
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (p.OUT/'CPU_preflight_stdout.txt').open('xb') as out,(p.OUT/'CPU_preflight_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight-worker'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E389_CPU_NONCE=nonce),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        p.require(proc.returncode==0,'Actual batch CPU contract/input verification completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,type=type(exc).__name__,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete',message='Original CPU Job/handle must close'))
    b=p.save('CPU_preflight_outcome_v1.json',dict(status='PASS_E389_CPU_CONTRACT_AND_ORIGINAL_RESOURCES_CLOSED' if not errors else 'E389_CPU_PREFLIGHT_STOP_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began))
    print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))


def make_clock(seconds):
    qpc,jobs,closer,support=p.helpers();clock=qpc.clock_module().NativeQPC();sample=clock.sample();birth,seconds_birth=p.common.native_birth()
    d=qpc.clock_module().make_descriptor(sample,owner_nonce=uuid.uuid4().hex,owner_pid=os.getpid(),owner_create_time=seconds_birth,wall_seconds=seconds)
    return qpc,jobs,closer,support,clock,d


def native_node(level):
    p.common.framework_free();qpc,jobs,closer,support,clock,unused=make_clock(10);d=p.load('native_smoke_deadline_v1.json')['descriptor']
    def budget():p.require(qpc.require_domain(d,clock.sample())<d['owner_deadline_tick'],'Same original CPU native clock')
    job=jobs.create_owned_job(check=budget)
    cmd=[p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--native-node',str(level-1)] if level else [p.BASE,'-I','-S','-B','-c','import time;time.sleep(60)']
    child=subprocess.Popen(cmd,cwd=ROOT,creationflags=4);job.attach_and_resume(child)
    p.save('native_node_'+str(level)+'_ready_v1.json',dict(pid=os.getpid(),child_pid=child.pid,child_in_job=child.pid in job.members(),sample=clock.sample(),model_calls=0))
    while True:budget();time.sleep(.1)


def native_smoke():
    p.common.framework_free();no_actual_case();qpc,jobs,closer,support,clock,d=make_clock(10)
    p.save('native_smoke_deadline_v1.json',dict(descriptor=d,scope='CPU three nested Jobs only, no network or GPU'))
    job=proc=cleanup=construction=None;errors=[];nodes=[]
    def budget():p.require(qpc.require_domain(d,clock.sample())<d['owner_deadline_tick'],'CPU native10sec total')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (p.OUT/'native_stdout.txt').open('xb') as out,(p.OUT/'native_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--native-node','1'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while (qpc.require_domain(d,clock.sample())-d['owner_start_tick'])/d['frequency_hz']<2:budget();time.sleep(.02)
            nodes=[p.load('native_node_'+str(i)+'_ready_v1.json') for i in (1,0)];members=job.members()
            p.require(nodes[0]['pid']==proc.pid and nodes[0]['child_pid']==nodes[1]['pid']
                and {nodes[0]['pid'],nodes[1]['pid'],nodes[1]['child_pid']}.issubset(members)
                and all(r['child_in_job'] for r in nodes),'Actual three nested Jobs/three descendant processes observed')
            for node in nodes:qpc.require_domain(d,node['sample'])
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,type=type(exc).__name__,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete',message='Original three-level Job tree/handle must close'))
    budget();b=p.save('native_smoke_result_v1.json',dict(status='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP' if not errors else 'E389_NATIVE_CPU_STOP',
        nested_job_levels=3,descendant_processes=3,nodes=nodes,owned_cleanup=cleanup,errors=errors,new_model_calls=0,new_GPU_calls=0))
    print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))


def ready():
    p.common.framework_free();no_actual_case();protocol=p.load('batch_protocol_v1.json');cpu=p.load('CPU_preflight_outcome_v1.json');native=p.load('native_smoke_result_v1.json')
    for r in (cpu,native):
        c=r['owned_cleanup'];p.require(not r['errors'] and c['job_empty'] and c['job_close']['closed'] and c['popen_close']['physical_handle_closed'] and not c['failure_facts'],'Original CPU preflight and native Job/handles closed')
    review=p.load('CPU_preflight_review_v1.json');p.require(review['status']=='PASS_E389_THIRD5_REAL_INPUT_CONTRACT_CPU_ONLY','Real third-five inputs and expected columns checked')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    cases=p.load('case_binding_index_v1.json')['cases'];startup=[]
    for r in cases:
        i=r['index'];cp=p.read(r['protocol_binding']['path'])
        for row in cp['materials']:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Reviewed frozen inputs still unchanged')
        b=case_save(i,'startup_acceptance_v1.json',dict(status='PASS_E389_ONE_DIRECTION_STARTUP_GPU_NOT_STARTED',direction_index=i,
            protocol_binding=r['protocol_binding'],CPU_plan_binding=r['CPU_plan_binding'],
            native_smoke_binding=p.snapshot(p.BATCH_NS+'/native_smoke_result_v1.json')['binding'],
            shared_batch_CPU_preflight_binding=p.snapshot(p.BATCH_NS+'/CPU_preflight_review_v1.json')['binding'],
            individual_gpu_case_not_executed=True,per_case_cpu_or_native_smoke_not_falsely_claimed=True,
            outer_column_cap_seconds=240,outer_batch_cap_seconds=900,GPU_started=False))
        startup.append(dict(index=i,binding=b))
    b=p.save('startup_acceptance_v1.json',dict(status='PASS_E389_THIRD5_BATCH_CPU_STARTUP_GPU_NOT_STARTED',
        batch_protocol_binding=p.snapshot(p.BATCH_NS+'/batch_protocol_v1.json')['binding'],
        case_index_binding=p.snapshot(p.BATCH_NS+'/case_binding_index_v1.json')['binding'],
        CPU_preflight_binding=p.snapshot(p.BATCH_NS+'/CPU_preflight_review_v1.json')['binding'],
        native_smoke_binding=p.snapshot(p.BATCH_NS+'/native_smoke_result_v1.json')['binding'],case_startup_bindings=startup,
        new_GPU_authorization_required=True,actual_new_direction_columns=0))
    print(json.dumps(dict(status='PASS_E389_BATCH_READY_CPU_ONLY',binding=b)),flush=True)


def run_batch():
    p.common.framework_free();p.require(p.DIRECTION_INDEX is None,'Original batch owner namespace')
    protocol=p.load('batch_protocol_v1.json');auth=p.load('user_authorization_v1.json');ready_=p.load('startup_acceptance_v1.json')
    p.require(auth['scope']==SCOPE and auth['direct_human_reply_confirmed'] is True
        and auth['batch_protocol_binding']==p.snapshot(p.BATCH_NS+'/batch_protocol_v1.json')['binding']
        and auth['startup_binding']==p.snapshot(p.BATCH_NS+'/startup_acceptance_v1.json')['binding']
        and auth['batch_source_binding']==p.snapshot(SOURCE)['binding']
        and auth['direction_indices']==list(INDICES) and auth['total_seconds_authorized']==900,
        'Separate actual third-five human authorization, CPU preparation cannot start this batch')
    p.require(ready_['case_index_binding']==p.snapshot(p.BATCH_NS+'/case_binding_index_v1.json')['binding'],
        'Original case binding index cannot drift after human acceptance')
    frozen_cases={r['index']:r for r in p.load('case_binding_index_v1.json')['cases']}
    p.require(not (p.OUT/'batch_deadline_v1.json').exists(),'One batch only; no retry')
    qpc,jobs,closer,support,clock,d=make_clock(900);job=proc=cleanup=construction=None;errors=[];completed=[];closures=[]
    p.save('batch_deadline_v1.json',dict(descriptor=d,protocol_binding=auth['batch_protocol_binding'],authorization_binding=p.snapshot(p.BATCH_NS+'/user_authorization_v1.json')['binding']))
    def elapsed():return (qpc.require_domain(d,clock.sample())-d['owner_start_tick'])/d['frequency_hz']
    def budget(limit=880):
        p.require(elapsed()<limit and not (p.OUT/'STOP.json').exists(),'Independent original batch/column time and STOP')
        p.require(budget_files()<=protocol['batch_output_bytes'],'Whole batch output cap')
        if job is not None:
            members=job.members();p.require(len(members)<=6 and sum(r['rss_bytes'] for r in members.values())<8<<30,'Whole nested batch process/RSS cap')
    try:
        for row in protocol['sources']+protocol['protected']:p.verify(row,budget)
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        for entry in ready_['case_startup_bindings']:
            index=entry['index'];p.require(index==INDICES[len(completed)],'Fixed original order, never choose a direction from results')
            budget();p.require(elapsed()<=640,'Need original240sec column window plus20sec batch cleanup; do not launch a short remaining column')
            p.require(not job.members(),'Prior column has no live descendant before next direction')
            p.require(entry['binding']==p.snapshot(case_path(index,'startup_acceptance_v1.json'))['binding']
                and frozen_cases[index]['protocol_binding']==p.snapshot(case_path(index,'protocol_v1.json'))['binding']
                and frozen_cases[index]['CPU_plan_binding']==p.snapshot(case_path(index,'CPU_review_plan_v1.json'))['binding'],
                'Every child protocol/startup/reviewer binding matches the frozen accepted batch')
            cp=p.read(case_path(index,'protocol_v1.json'));cplan=p.snapshot(case_path(index,'CPU_review_plan_v1.json'))['binding']
            childauth=dict(scope=p.SCOPE,direct_human_reply=auth['direct_human_reply'],direct_human_reply_confirmed=True,
                protocol_binding=p.snapshot(case_path(index,'protocol_v1.json'))['binding'],CPU_plan_binding=cplan,
                orchestrator_binding=p.snapshot(p.COORD)['binding'],startup_acceptance_binding=entry['binding'],
                accepted_batch_authorization_binding=p.snapshot(p.BATCH_NS+'/user_authorization_v1.json')['binding'],
                containing_batch_descriptor=d,outer_whole_column_cap_seconds=240,outer_whole_batch_cap_seconds=900,
                parameter_directions_authorized=1,automatic_retries=0,training_authorized=False)
            case_save(index,'user_authorization_v1.json',childauth)
            start=elapsed();limit=min(start+240,880)
            with (p.OUT/f'column_{index:02d}_stdout.txt').open('xb') as out,(p.OUT/f'column_{index:02d}_stderr.txt').open('xb') as err:
                proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/p.START),'--launch'],cwd=ROOT,
                    env=dict(os.environ,E389_DIRECTION_INDEX=str(index)),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
                while proc.poll() is None:budget(limit);time.sleep(.1)
            p.require(proc.returncode==0,'Complete actual direction and independent CPU review before next column')
            fact=closer.close_original_popen_handle(proc);p.require(fact['physical_handle_closed'] and fact['primary_failure'] is None,'Original column root handle closed')
            closures.append(dict(index=index,close=fact));proc=None
            child=p.read(case_path(index,'coordinator_result_v1.json'));cr=p.read(case_path(index,'author_review_v1.json'))
            p.require(child['status']=='PASS_ONE_REAL_DIRECTION_AND_CPU_WITHIN_600_SECONDS' and not child['errors']
                and cr['all28_adjoint_checks_passed'] and cr['all13_primal_arrays_exact'] and cr['all173_and_atomic_protection_checked'],
                'Every exact primal/history/28 adjoint/full protection check passed')
            p.require(not job.members(),'Completed column has no original live descendant')
            completed.append(dict(index=index,seconds=elapsed()-start,CPU_review_binding=p.snapshot(case_path(index,'author_review_v1.json'))['binding'],
                protection_binding=cr['protection_binding'],column_root_close=fact))
            p.save(f'column_{index:02d}_completion_v1.json',completed[-1]);budget(limit)
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,type=type(exc).__name__,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete',message='Original batch Job must close'))
    if elapsed()>=900:errors.append(dict(type='OriginalDeadlineExceeded',message='No case/batch extension'))
    result=dict(status='PASS_E389_FIVE_REAL_DIRECTIONS_AND_FULL_CPU_REVIEW' if not errors and len(completed)==5 else 'E389_BATCH_STOP_NO_AUTOMATIC_RETRY',
        errors=errors,completed_columns=completed,original_column_root_closures=closures,outer_owned_cleanup=cleanup,total_seconds=elapsed(),
        no_partial_raw_or_unknown_column_admitted=True,prefix_requires_independent_postrun_original_resource_review=True,
        maximum_total_network_fields=4000,new_parameter_points=0,new_updates=0,new_solves=0,automatic_later_batches=False,training_authorized=False)
    b=p.save('batch_coordinator_result_v1.json',result);print(json.dumps(dict(status=result['status'],binding=b,errors=errors)),flush=True)
    return int(bool(errors))


def launch():
    p.common.framework_free();p.require((p.OUT/'user_authorization_v1.json').exists() and not (p.OUT/'batch_deadline_v1.json').exists(),'Separately accepted unconsumed third-five actual batch')
    unused,unused,closer,unused=p.helpers();proc=None;closed=None;errors=[]
    try:
        with (p.OUT/'root_stdout.txt').open('xb') as out,(p.OUT/'root_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--run'],cwd=ROOT,
                stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=910)
        p.require(proc.returncode==0,'Actual five-column batch and independent CPU complete')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if proc is not None:
            if proc.poll() is None:proc.kill();proc.wait(timeout=5)
            closed=closer.close_original_popen_handle(proc);p.require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'Original batch coordinator handle closed')
    b=p.save('root_batch_outcome_v1.json',dict(status='PASS_E389_BATCH_ROOT_CLOSED' if not errors else 'E389_BATCH_ROOT_STOP',
        errors=errors,original_handle_close=closed,root_guard_not_an_execution_extension=True,automatic_retries=0,new_updates=0))
    print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['--prepare']:prepare()
    elif args==['--preflight']:sys.exit(preflight())
    elif args==['--preflight-worker']:preflight_worker()
    elif args==['--native-smoke']:sys.exit(native_smoke())
    elif len(args)==2 and args[0]=='--native-node':native_node(int(args[1]))
    elif args==['--ready']:ready()
    elif args==['--launch']:sys.exit(launch())
    elif args==['--run']:sys.exit(run_batch())
