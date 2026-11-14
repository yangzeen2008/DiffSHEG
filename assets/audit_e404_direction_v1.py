"""CPU real-input startup checks, or independent review of an actual future JVP."""
from pathlib import Path
import ast,json,math,os,subprocess,sys,time
from decimal import Decimal,localcontext
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e404_direction_v1 as p
SOURCE='assets/audit_e404_direction_v1.py'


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
        p.require(time.monotonic()-began<(90 if preflight else 80) and not (p.OUT/'STOP.json').exists() and not (ROOT/p.BATCH_NS/'STOP.json').exists(),'Owned CPU phase/STOP')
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
        if preflight:
            if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row),budget)
            else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Large input original identity only during CPU preflight')
        elif not preflight:
            if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row),budget)
            else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Consumed original large input identity unchanged')
    manifest=get('manifest');spec=get('normal_spec')
    with np.load(ROOT/material['normals']['binding']['path'],allow_pickle=False) as z:normals=z['normals'].copy()
    with np.load(ROOT/material['anchor_raw']['binding']['path'],allow_pickle=False) as z:archive={k:z[k].copy() for k in z.files if k.startswith('fixed_candidate_')}
    p.require(len(archive)==13 and manifest['current_gradient_anchor_hash']==spec['anchor_hash']==protocol['temporary_anchor_hash'],'Original exact E346 archived13 arrays/current direction anchor')
    coefficients=archived_normal_review(np,normals,spec,p.require)
    if preflight:
        from fractions import Fraction as F
        # Only existing output arrays and admitted receipts. Do not invoke the
        # future materializer, a real model, or a fake new-direction capture.
        for role in ('direction','anchor_delta'):
            p.require(p.common.identity(p.common.plain(ROOT/material[role]['binding']['path']))==material[role]['identity'],'Full parameter input identity only; no full map read in CPU preparation')
        prediction=get('signed_prediction');design=get('acquisition_design');admission=get('signed_source_admission')
        p.require(material['direction']['binding']==admission['gradient_map']['binding']==protocol['signed_gradient_binding'] and protocol['direction_named_digest']==admission['gradient_map']['named_digest'],'Actual admitted composite parameter map, named digest and fixed input')
        p.require(protocol['direction_index']==20 and protocol['direction_sign']==-1 and protocol['direction_raw_norm']==prediction['parameter_norm']==design['raw_gradient_normalizer'] and protocol['direction_raw_squared_norm']==admission['descriptive_parameter_information']['squared_norm'],'Fixed negative direction and positive measured normalization')
        oldb=design['original_normal_spec_binding'];p.require(p.snapshot(oldb['path'],budget)['binding']==oldb,'Original20 normal spec binding');old=p.read(oldb['path'])
        p.require(spec['expected_native_adjoint_response']==[r+[prediction['native28_predictions'][i]['expected_native_adjoint']] for i,r in enumerate(old['expected_native_adjoint_response'])],'Keep original20 columns and append one non-zero-filled predicted column')
        raw=[-F(math.sqrt(manifest['current20_Gram'][j][j]))*F(r['observed_parameter_adjoint'])/F(protocol['direction_raw_norm']) for j,r in enumerate(admission['adjoint_checks'])]
        for i,row in enumerate(prediction['native28_predictions']):
            value=F(spec['native_chain_factors'][i])*sum((F(a)*v for a,v in zip(spec['recovery28_from_current20'][i],raw)),F(0))
            exact=row['exact_expression_from_archived_rounded_observations']
            p.require(value==F(int(exact['numerator']),int(exact['denominator'])) and row['expected_native_adjoint']!=0,'All28 exact rounded-observation expressions independently reconstructed; preserve small nonzero predictions')
        with np.load(ROOT/material['extra_output_seed']['binding']['path'],allow_pickle=False) as z:seed={k:z[k].copy() for k in ('cotangent','original_anchor_committed')}
        p.require(seed['cotangent'].shape==(1,60,192) and seed['cotangent'].dtype==np.float64 and np.isfinite(seed['cotangent']).all() and np.any(seed['cotangent']) and np.array_equal(seed['original_anchor_committed'],archive['fixed_candidate_committed']),'Actual fixed output q at exact saved E346 output')
        parsed=[]
        for path in (p.SOURCE,p.ADAPTER,p.COORD,p.REVIEW,p.START,'assets/signed_direction_e404_v1.py'):
            tree=ast.parse((ROOT/path).read_bytes());parsed.append(path)
            p.require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','grad','Adam','SGD','AdamW','step') for n in ast.walk(tree)),'No reverse-mode, solver or optimizer calls in new executor sources')
        adapter=(ROOT/p.ADAPTER).read_text('utf8');old_adapter=(ROOT/'assets/directional_response_forward_ad_e380_v1.py').read_text('utf8')
        p.require(adapter.replace('ONE_E346_CERTIFICATE_DIRECTION_REAL_FORWARD_AD','ONE_E346_EXISTING_DIRECTION_REAL_FORWARD_AD_SMOKE')==old_adapter,'Original actual forward AD algorithm byte-identical except authorized scope')
        worker=(ROOT/p.SOURCE).read_text('utf8')
        p.require('consume=signed.consume' in worker and 'signed_receipt=signed.receipt()' in worker and 'model=CompleteReference(' in worker and worker.index('capture_binding=snapshot(')<worker.index('receipt=dict(status='),'Real complete reference and durable raw capture before final state receipt')
        old_gate=get('native_gate_receipt');p.require(old_gate['status']=='PASS_NATIVE_GATE_PREFLIGHT_ON_EXISTING_REAL_OUTPUTS' and old_gate['passed_original173_metrics']==147 and old_gate['passed_original42_regions']==41 and old_gate['passed_lower_floors']==1440 and old_gate['existential_upper_guard_passed'],'Existing complete original native gate facts retained')
        budget();result=dict(status='PASS_E404_REAL_INPUT_CPU_STARTUP_PREFLIGHT_ONLY',original28_predictions_independently_reassembled=True,archived_output_normal_rows_rehashed=20,original13_saved_arrays_loaded=True,actual_output_q_binding=material['extra_output_seed']['binding'],parsed_executor_sources=parsed,
            full_parameter_map_reads=0,large_parameter_inputs_identity_only=True,actual_JVP_observations=0,actual_direction_materializer_not_invoked=True,actual_capture_review_not_invoked=True,no_fake_model_or_tangent_inputs=True,
            new_GPU_calls=0,new_model_calls=0,new_AD_operations=0,new_parameter_directions=0,new_solves=0,new_parameter_points=0,new_updates=0,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak)
        binding=p.save('real_input_CPU_preflight_v1.json',result)

    else:
        outcome=p.load('actual_outcome_v1.json');w=p.load('worker_result_v1.json');clean=outcome['owned_cleanup']
        p.require(outcome['status']==w['status']=='COMPLETE_ONE_E404_DIRECTION_CAPTURE_NO_ADMISSION' and not outcome['errors']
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
        construction_binding=w['signed_direction_binding'];p.require(p.snapshot(construction_binding['path'],budget)['binding']==construction_binding,'Actual signed materialization receipt binding')
        construction=p.read(construction_binding['path'])
        p.require(construction['direction_sign']==-1 and construction['positive_raw_normalizer']==protocol['direction_raw_norm'] and construction['source_gradient_binding']==material['direction']['binding'] and construction['source_gradient_full_SHA_and_named_digest']==w['direction_input'],'Actual negative signed full input stream, never substitute theoretical target')
        with np.load(ROOT/material['extra_output_seed']['binding']['path'],allow_pickle=False) as z:seed={k:z[k].copy() for k in ('cotangent','original_anchor_committed')}
        from assets.signed_direction_e404_v1 import composite_review
        composite=composite_review(np,captured,seed,construction,protocol,budget,p.require)
        composite_binding=p.save('extra_composite_adjoint_review_v1.json',composite)
        result=review_capture(np,captured,archive,normals,spec,protocol,budget,p.require,direction_index=protocol['direction_index'])
        result.update(raw_binding=w['raw_binding'],original_worker_exit=exit_fact,source_state_and_resources_restored=True,
            CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,training_authorized=False,new_parameter_points=0,new_updates=0)
        binding=p.save('all28_adjoint_and13_primal_review_v1.json',result)
        from assets.column_protection_e404_v1 import protect
        protection_binding=protect(np,torch,captured,material,protocol,budget,p.require)
        from assets.certificate_new_column_e403_v1 import evaluate
        certificate_review=evaluate(p.read(protection_binding['path']),get('certificate_packet'),get('certificate'),get('primitive_model'),get('protection_numeric_plan'),p.require)
        certificate_binding=p.save('actual_new_column_certificate_review_v1.json',certificate_review)
        p.require(not certificate_review['original_certificate_still_annihilates_this_serialized_column'] and certificate_review['negative_at_inherited_numeric_agreement_limits'],'New actual column must corroborate fixed negative certificate direction at original numeric agreement limits; no feasibility claim')

        result['CPU_seconds']=time.monotonic()-began
        full_budget_peak=process.memory_info().rss
        peak=max(peak,full_budget_peak)
        p.save('author_review_v1.json',dict(all173_and_atomic_protection_checked=True,protection_binding=protection_binding,extra_composite_adjoint_checked=True,extra_composite_adjoint_binding=composite_binding,certificate_new_column_checked=True,certificate_new_column_binding=certificate_binding,direction_index=protocol['direction_index'],status=result['status'],review_binding=binding,all28_adjoint_checks_passed=True,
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
        p.require(time.monotonic()-began<110 and not (p.OUT/'STOP.json').exists() and not (ROOT/p.BATCH_NS/'STOP.json').exists(),'CPU preflight parent80sec/STOP')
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
    status='PASS_E404_EXECUTOR_REAL_INPUTS_PREPARED_GPU_NOT_STARTED' if not errors else 'E404_CPU_PREFLIGHT_STOP_NO_RETRY'
    b=p.save('prepared_review_v1.json',dict(status=status,errors=errors,owned_cleanup=cleanup,CPU_parent_seconds=time.monotonic()-began,
        CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],GPU_started=False,new_model_calls=0,new_AD_operations=0))
    print(json.dumps(dict(status=status,binding=b,errors=errors)),flush=True);return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:sys.exit(prepare())
    elif sys.argv[1:]==['--preflight-child']:review(True)
    elif sys.argv[1:]==['--run']:review(False)
