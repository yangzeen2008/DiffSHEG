"""CPU real-input startup checks, or independent review of an actual future JVP."""
from pathlib import Path
import ast,json,math,os,subprocess,sys,time
from decimal import Decimal,localcontext
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e392_direction_v1 as p
SOURCE='assets/audit_e392_direction_v1.py'


def review(preflight=False):
    p.common.framework_free();began=time.monotonic();protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json')
    descriptor=clock=qpc=None;deadline=None;torch=None;process=None;peak=0
    if not preflight:
        qpc,unused,unused,unused=p.helpers();clock=qpc.clock_module().NativeQPC()
        descriptor=p.load('pipeline_deadline_v1.json')['descriptor']
        p.require(os.getppid()==descriptor['owner_pid'],'Original shared owner runs independent CPU review')
        deadline=min(qpc.require_domain(descriptor,clock.sample())+80*descriptor['frequency_hz'],descriptor['owner_start_tick']+580*descriptor['frequency_hz'])
    def budget():
        nonlocal peak
        p.require(time.monotonic()-began<(60 if preflight else 80) and not (p.OUT/'STOP.json').exists() and not (ROOT/p.BATCH_NS/'STOP.json').exists(),'Owned CPU phase/STOP')
        if descriptor is not None:p.require(qpc.require_domain(descriptor,clock.sample())<deadline,'Same original CPU580 total phase deadline')
        if process is not None:
            peak=max(peak,process.memory_info().rss);p.require(peak<2<<30,'CPU2GiB cap')
        if torch is not None:p.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No model/dataset/trainer import or CUDA initialization')
    for row in protocol['sources']+protocol['protected']:p.verify(row,budget)
    p.require(p.snapshot(SOURCE)['binding']==plan['source_binding'] and p.snapshot(p.NS+'/protocol_v1.json')['binding']==plan['protocol_binding'],'Exact independent reviewer and protocol')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    from assets.worker_platform_cache_e390_v1 import install as install_platform
    platform_name='CPU_preflight_platform_metadata_v1.json' if preflight else 'platform_metadata_before_worker_v1.json'
    if not preflight:p.require(p.snapshot(p.NS+'/'+platform_name,budget)['binding']==p.load('request_v1.json')['platform_metadata_binding'],'Original owned platform metadata for independent CPU review')
    install_platform(p.load(platform_name)['actual_metadata'],p.require)
    import numpy as np
    import torch as real_torch
    import psutil
    torch=real_torch;torch.set_num_threads(1);process=psutil.Process()
    from assets.one_direction_data_e384_v1 import stream,archived_normal_review,review_capture
    material={r['role']:r for r in protocol['materials']};get=lambda key:p.read(material[key]['binding']['path'])
    for row in protocol['materials']:
        if preflight and row['role'] not in ('anchor_delta','direction'):p.verify(p.clean_row(row),budget)
        elif not preflight:
            if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row),budget)
            else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Consumed original large input identity unchanged')
    manifest=get('manifest');spec=get('normal_spec')
    with np.load(ROOT/material['normals']['binding']['path'],allow_pickle=False) as z:normals=z['normals'].copy()
    with np.load(ROOT/material['anchor_raw']['binding']['path'],allow_pickle=False) as z:archive={k:z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    p.require(len(archive)==13 and manifest['current_gradient_anchor_hash']==spec['anchor_hash']==protocol['temporary_anchor_hash'],'Original exact E346 archived13 arrays/current direction anchor')
    coefficients=archived_normal_review(np,normals,spec,p.require)
    if preflight:
        # Actual immutable inputs, never substitute callbacks or fake model outputs.
        direction=stream(material['direction'],manifest['named_layout'],np,ROOT,p.common,budget,named_digest=protocol['direction_named_digest'])
        anchor=stream(material['anchor_delta'],manifest['named_layout'],np,ROOT,p.common,budget)
        p.require(math.isclose(direction['squared_norm'],protocol['direction_raw_squared_norm'],rel_tol=1e-10,abs_tol=1e-12),'Full real direction norm independently reproduces selected Gram diagonal')
        p.require(manifest['current28_metrics']==spec['metric_order'] and manifest['current20_maps'][protocol['direction_index']]['binding']==material['direction']['binding'],'No direction/order replacement')
        with localcontext() as ctx:
            ctx.prec=60
            D=Decimal.from_float;H=[[D(float(v)) for v in row] for row in manifest['current20_Gram']]
            for k in range(28):
                budget()
                for i in range(20):
                    want=D(float(spec['expected_native_adjoint_response'][k][i]))
                    value=sum((D(float(coefficients[k,j]))*H[j][i] for j in range(20)),Decimal(0))/D(float(spec['unit_direction_norms'][i]))
                    p.require(abs(value-want)<=Decimal('1e-10')+Decimal('1e-12')*abs(want),'All560 independent Decimal60 expectation entries, not real JVP observations')
        parsed=[]
        for source in (p.SOURCE,p.ADAPTER,p.COORD,p.REVIEW,p.START,'assets/one_direction_data_e380_v1.py'):
            tree=ast.parse((ROOT/source).read_bytes());parsed.append(source)
            p.require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','grad','Adam','SGD','AdamW','step') for n in ast.walk(tree)), 'No reverse-mode/new solver/update calls in actual executor or reviewer')
        adapter=(ROOT/p.ADAPTER).read_text('utf8');worker=(ROOT/p.SOURCE).read_text('utf8')
        p.require(adapter.index('on_capture(captured)')<adapter.index('require(source_probe() == entry')
            and "mode='normal'" in adapter and 'forward_ad.make_dual(' in adapter and "branch='cold_start'" in adapter
            and 'model=CompleteReference(' in worker and "role='fixed_total'" not in worker,'Actual complete-reference loader and checkpoint-free capture before restoration hashes')
        old=get('native_gate_receipt');p.require(old['status']=='PASS_NATIVE_GATE_PREFLIGHT_ON_EXISTING_REAL_OUTPUTS'
            and old['passed_original173_metrics']==147 and old['passed_original42_regions']==41
            and old['passed_lower_floors']==1440 and old['existential_upper_guard_passed'],'Existing full native gate facts retained, no new quality claimed')
        stopped=get('prior_actual_pre_worker_stop');exited=get('prior_actual_stop_exit_review')
        p.require(stopped['errors'][0]['message']=='Fresh exact original GPU with10GiB free'
            and stopped['owned_cleanup'] is None and stopped['result'] is None
            and exited['inner_job_creation_not_reached'] and exited['actual_worker_creation_not_reached']
            and exited['outer_job_empty_and_closed'] and exited['all_created_parent_and_coordinator_handles_closed'],
            'Actual previous pre-worker stop has no inner resources to close; original failure remains stopped')
        run_node=next(n for n in ast.parse(worker).body if isinstance(n,ast.FunctionDef) and n.name=='run')
        final=next(n for n in run_node.body if isinstance(n,ast.Try)).finalbody
        p.require(any(isinstance(n,ast.If) and isinstance(n.test,ast.BoolOp) and isinstance(n.test.op,ast.Or)
            and len(n.test.values)==3 and all(isinstance(test,ast.Compare) and isinstance(test.left,ast.Name)
                and test.left.id==name and isinstance(test.ops[0],ast.IsNot)
                and isinstance(test.comparators[0],ast.Constant) and test.comparators[0].value is None
                for test,name in zip(n.test.values,('job','proc','construction'))) for n in final),
            'Cleanup failure assertion is gated by actual inner resource construction, AST-reviewed only')
        resource_node=next(n for n in ast.parse(worker).body if isinstance(n,ast.FunctionDef) and n.name=='resource_preflight')
        resource_text=ast.get_source_segment(worker,resource_node)
        p.require(resource_text.index("save('resource_inventory_before_worker_v1.json'")<resource_text.index("row=result.stdout.decode()")
            and 'int(row[2])>=10240' in resource_text,'Record actual inventory before unchanged guard; no reduction of required memory')
        budget()
        result=dict(status='PASS_E392_REAL_INPUT_CPU_STARTUP_PREFLIGHT_ONLY',direction_input=direction,anchor_input=anchor,
            full_original_material_SHAs_verified=True,original552_named_coordinates_verified=True,
            expected_entries_independently_reviewed=560,archived_output_normal_rows_rehashed=20,parsed_executor_sources=parsed,
            actual_JVP_observations=0,actual_capture_review_not_invoked=True,numerical_adjoints_tolerance_frozen_before_execution=True,
            scientific_caps_unchanged=True,original173_42_1440_upper_gate_receipt_retained=True,
            prior_pre_worker_actual_stop_and_all_created_resource_closure_verified=True,
            resource_observation_and_uncreated_cleanup_fixes_AST_reviewed_only=True,
            new_GPU_calls=0,new_model_calls=0,new_AD_operations=0,new_solves=0,new_parameter_points=0,new_updates=0,
            CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak)
        binding=p.save('real_input_CPU_preflight_v1.json',result)
    else:
        outcome=p.load('actual_outcome_v1.json');w=p.load('worker_result_v1.json');clean=outcome['owned_cleanup']
        p.require(outcome['status']==w['status']=='COMPLETE_ONE_E392_DIRECTION_CAPTURE_NO_ADMISSION' and not outcome['errors']
            and clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],'GPU child and inner Job closed before independent CPU review')
        p.require(w['actual_counts']==dict.fromkeys(('joint','audio','expression','gesture'),800)
            and w['source_probe_restored'] and w['original_parameter_and_buffer_objects_and_versions_restored']
            and w['state_hash_before']==w['state_hash_after']==protocol['derived_encoder_hash']
            and w['temporary_E346_and_B1_restored'] and w['durable_capture_before_post_hash']
            and w['new_parameter_points']==w['optimizer_updates']==w['parameter_VJPs']==0,'Actual original state, objects, zero-update and exact direction count')
        for role in ('anchor_delta','direction'):p.require(w['anchor_input' if role=='anchor_delta' else 'direction_input']['binding']==material[role]['binding'],'Actual source inputs match fixed plan')
        p.require(w['direction_input']['full_SHA_verified'] and w['direction_input']['named_digest']==protocol['direction_named_digest']
            and w['anchor_input']['full_SHA_verified'],'Actual full input SHA and named digest receipts')
        from assets.audit_e277_original_double_cfm_preflight_r3 import not_live
        exit_fact=not_live(w)
        p.require(p.snapshot(w['raw_binding']['path'],budget)['binding']==w['raw_binding']==p.load('direction_capture_v1.json')['raw_binding'],'Complete original durable capture binding')
        with np.load(ROOT/w['raw_binding']['path'],allow_pickle=False) as z:captured={k:z[k].copy() for k in z.files}
        result=review_capture(np,captured,archive,normals,spec,protocol,budget,p.require,direction_index=protocol['direction_index'])
        result.update(raw_binding=w['raw_binding'],original_worker_exit=exit_fact,source_state_and_resources_restored=True,
            CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,training_authorized=False,new_parameter_points=0,new_updates=0)
        binding=p.save('all28_adjoint_and13_primal_review_v1.json',result)
        from assets.column_protection_e392_v1 import protect
        protection_binding=protect(np,torch,captured,material,protocol,budget,p.require)
        result['CPU_seconds']=time.monotonic()-began
        full_budget_peak=process.memory_info().rss
        peak=max(peak,full_budget_peak)
        p.save('author_review_v1.json',dict(all173_and_atomic_protection_checked=True,protection_binding=protection_binding,direction_index=protocol['direction_index'],status=result['status'],review_binding=binding,all28_adjoint_checks_passed=True,
            all13_primal_arrays_exact=True,all3_internal_prefix_tangents_checked=True,actual_parameter_directions=1,
            actual_field_calls_per_network=800,actual_JVP_compatibility_verified_for_this_one_direction_only=True,
            full20_operator_cost_or_quality_not_admitted=True,original173_42_1440_upper_preserved=True,
            CPU_seconds=result['CPU_seconds'],CPU_peak_RSS_bytes=peak,new_parameter_points=0,new_updates=0,training_authorized=False))
    for row in protocol['sources']+protocol['protected']:p.verify(row,budget)
    budget();print(json.dumps(dict(status=result['status'],binding=binding,CPU_seconds=result['CPU_seconds'])),flush=True)


def prepare():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    p.require(not (p.OUT/'run_consumed_v1.json').exists() and not (p.OUT/'CPU_preflight_consumed_v1.json').exists(),'Once-only startup CPU preflight')
    p.save('CPU_preflight_consumed_v1.json',dict(scope='CPU real inputs, no actual model or AD',parent_pid=os.getpid(),automatic_retries=0))
    unused,jobs,closer,support=p.helpers();job=proc=construction=cleanup=None;errors=[];began=time.monotonic()
    def budget():
        p.require(time.monotonic()-began<80 and not (p.OUT/'STOP.json').exists() and not (ROOT/p.BATCH_NS/'STOP.json').exists(),'CPU preflight parent80sec/STOP')
        if job is not None:
            members=job.members();rss=sum(x['rss_bytes'] for x in members.values())
            if not (len(members)<=1 and rss<2<<30):
                p.save('CPU_preflight_guard_stop_facts_v1.json',dict(members=members,count=len(members),RSS_bytes=rss,RSS_limit_bytes=2<<30,maximum_processes=1,seconds=time.monotonic()-began))
                p.require(False,'CPU preflight owned process/RSS bound: '+json.dumps(members))
    try:
        from assets.worker_platform_cache_e390_v1 import collect
        p.save('CPU_preflight_platform_metadata_v1.json',dict(actual_metadata=collect()))
        budget()
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (p.OUT/'CPU_preflight_stdout.txt').open('xb') as out,(p.OUT/'CPU_preflight_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--preflight-child'],cwd=ROOT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=out,stderr=err,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        p.require(proc.returncode==0,'Real original-input CPU startup preflight completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,type=type(exc).__name__,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete',message='CPU preflight original Job/handle must close'))
    status='PASS_E392_EXECUTOR_REAL_INPUTS_PREPARED_GPU_NOT_STARTED' if not errors else 'E392_CPU_PREFLIGHT_STOP_NO_RETRY'
    b=p.save('prepared_review_v1.json',dict(status=status,errors=errors,owned_cleanup=cleanup,CPU_parent_seconds=time.monotonic()-began,
        CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],GPU_started=False,new_model_calls=0,new_AD_operations=0))
    print(json.dumps(dict(status=status,binding=b,errors=errors)),flush=True);return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:sys.exit(prepare())
    elif sys.argv[1:]==['--preflight-child']:review(True)
    elif sys.argv[1:]==['--run']:review(False)
