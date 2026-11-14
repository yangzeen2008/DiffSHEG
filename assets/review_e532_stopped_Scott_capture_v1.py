# -*- coding: utf-8 -*-
"""CPU numeric review of a stopped capture; never upgrade its runtime outcome."""
from pathlib import Path
import ast,json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import common_anchor_runtime_e530_v1 as p
from assets.finalize_e431_screen23_v1 import closed
NS='logs/e532_stopped_Scott_capture_CPU_20261020';OUT=ROOT/NS
SOURCE='assets/review_e532_stopped_Scott_capture_v1.py'
ACTUAL=p.NS


def bind(path):return p.c.snapshot(path)['binding']


def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    p.c.require(len(raw)<24<<20,'Compact actual-capture CPU review')
    with (OUT/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)


def worker():
    p.c.framework_free();started=time.monotonic();plan=p.read(NS+'/CPU_plan_v1.json');token=p.read(NS+'/CPU_consumed_v1.json')
    p.c.require(os.getppid()==token['parent_pid'] and os.environ.get('E532_NONCE')==token['nonce']
        and bind(NS+'/CPU_plan_v1.json')==token['plan_binding'],'Actual owned offline CPU review')
    original=p.read(plan['actual_plan_binding']['path']);blocked={str((ROOT/x).resolve()).casefold() for x in original['blocked_parameter_paths']}
    def audit(event,args):
        p.c.require(event not in ('subprocess.Popen','socket.__new__'),'No CPU child or network')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):p.c.require(str(Path(os.fsdecode(args[0])).resolve()).casefold() not in blocked,'No model/checkpoint or parameter-map content')
    sys.addaudithook(audit)
    from assets.worker_platform_cache_e390_v1 import install
    install(p.read(original['platform_binding']['path'])['actual_metadata'],p.c.require)
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,torch,psutil
    torch.set_num_threads(1);process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        p.c.require(time.monotonic()-started<90 and peak<2<<30 and not torch.cuda.is_initialized() and not (OUT/'STOP.json').exists()
            and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'CPU90s/2GiB/no model/no CUDA/STOP')
    def arrays(b):
        p.binding_check(b,budget)
        with np.load(ROOT/b['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
    from assets.common_anchor_direction00_e529_v1 import load_reference,validate_capture
    case=p.read(original['joint_contract_binding']['path'])['cases'][0];spec=original['case_specs'][0]
    captured=arrays(plan['raw_capture_binding']);reference=load_reference(root=ROOT,np=np,require=p.c.require,case_id=case['case_id'])
    validate_capture(np=np,primal={k[7:]:v for k,v in captured.items() if k.startswith('primal_')},
        tangent={k[8:]:v for k,v in captured.items() if k.startswith('tangent_')},archived=reference,require=p.c.require)
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(p.read(original['original_runtime_protocol_binding']['path']),budget)
    from assets.case_response_e530_v1 import review
    saved=p.read(case['saved_native_values_binding']['path'])
    result=review(np,torch,captured,arrays(spec['scoring_only_inputs_binding']),case,
        p.read(original['physical_template_binding']['path']),p.read(spec['native_expression_context_binding']['path']),
        p.read(original['response_numeric_binding']['path']),saved['native']['profiles']['fixed_candidate'],
        [r['value'] for r in saved['all5985_actual_values']],budget,p.c.require)
    result.update(evidence_status='OFFLINE_NUMERIC_REVIEW_OF_STOPPED_CAPTURE_NOT_PROTOCOL_ADMISSION',
        original_E531_protocol_status='STOP_COMMON_E521_DIRECTION00_NO_RETRY',original_stop_not_overwritten=True,
        missing_GPU_completion_receipt=True,strict_GPU_file_isolation_was_not_met=True,
        original_generation_features_did_not_include_GT=True,not_admitted_for_parameter_solve=True)
    rb=save('saved_Scott_numeric_response_review_v1.json',result)
    for b in plan['bindings']:p.binding_check(b,budget)
    budget();save('CPU_worker_review_v1.json',dict(status='COMPLETE_OFFLINE_SCOTT_NUMERIC_REVIEW_ONLY',details_binding=rb,
        raw_capture_binding=plan['raw_capture_binding'],native_values=173,native_signed_responses=346,primitive_responses=5985,
        physical_sides=11970,OR_alternatives=13680,exact_E521_primal_arrays=13,
        no_new_network_or_parameter_AD=True,CPU_output_geometry_dual_levels=1,
        protocol_admitted=False,Wayne_JVP_executed=False,new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,
        CPU_seconds=time.monotonic()-started,CPU_peak_RSS_bytes=peak))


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
                env=dict(os.environ,**env['expected_CPU'],E532_NONCE=nonce,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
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



def main():
    p.c.framework_free();p.c.require(not OUT.exists(),'Fresh stopped-capture CPU namespace');OUT.mkdir()
    original=p.read(ACTUAL+'/execution_plan_v1.json');out=p.read(ACTUAL+'/actual_outcome_v1.json')
    phase=p.read(ACTUAL+'/Scott_GPU_owned_phase_outcome_v1.json')
    p.c.require(out['status']=='STOP_COMMON_E521_DIRECTION00_NO_RETRY' and not out['completed_phases']
        and phase['resources_closed'] and closed(phase['owned_cleanup']),'Exact stopped source and closed GPU')
    archived=p.read(ACTUAL+'/post_delivery_check_v1.json')
    for b in archived['bindings']:
        if b['path'].startswith(ACTUAL+'/'):p.binding_check(b)
    capture=p.read(ACTUAL+'/Scott_GPU/direction_capture_v1.json');p.binding_check(capture['raw_binding'])
    from assets.gpu_read_manifest_e532_v1 import partition
    denied=set(original['GPU_forbidden_scoring_and_old_outputs'])
    post=[dict(category=g,binding=r['binding']) for g in ('sources','protected','small_inputs') for r in original[g] if r['binding']['path'] in denied]
    early=[b for b in original['worker_bindings'] if b['path'] in denied]
    p.c.require(len(post)==4 and len(early)==2 and post[0]['binding']['path']=='logs/e346_joint55_fixed_point_20261018/finite_point_outputs_v1.npz',
        'Exact first forbidden postcheck and early scoring hash conflict')
    error_path=ROOT/ACTUAL/'Scott_GPU_stderr.txt';stderr=error_path.read_text('utf8')
    p.c.require('line 134, in gpu_worker' in stderr and "for row in plan['sources']+plan['protected']+plan['small_inputs']:verify(row,budget)" in stderr,
        'Frozen actual traceback reached post-restoration integrity loop')
    manifest=partition(original)
    p.c.require(not any(b['path'] in denied for b in manifest['GPU_startup_binding_checks'])
        and not any(r['binding']['path'] in denied for r in manifest['GPU_post_small_input_checks'])
        and {b['path'] for b in manifest['CPU_only_bindings']}=={x['binding']['path'] for x in post}|{b['path'] for b in early},
        'Partition fixes actual read contradictions without dropping parent integrity')
    conflict=save('actual_read_policy_conflict_and_partition_v1.json',dict(status='CONFIRMED_GPU_POSTCHECK_AND_EARLY_ARM_HASH_BOUNDARY_ERROR',
        actual_stderr_binding=bind(ACTUAL+'/Scott_GPU_stderr.txt'),original_outcome_binding=bind(ACTUAL+'/actual_outcome_v1.json'),
        postcheck_denied_inputs=post,startup_checks_before_audit_denied_inputs=early,proposed_partition=manifest,
        first_blocked_postcheck_was_archived_E346_output=True,
        scoring_GT_bytes_were_hashed_before_audit_not_used_as_generation_features=True,
        strict_file_isolation_not_satisfied=True,original_STOP_preserved=True,no_GPU_retry=True,
        source_path_restoration_proof='The frozen traceback reaches the post-input loop only after adapter primal parity/temporary-state/source restoration and outer source_probe/full-state checks returned. This path evidence is separate from the missing final GPU completion receipt.',
        scientific_caps_or_generation_model_changed=False,new_GPU_calls=0))
    bindings=[bind(SOURCE),bind('assets/gpu_read_manifest_e532_v1.py'),bind(ACTUAL+'/execution_plan_v1.json'),
        capture['raw_binding'],bind(ACTUAL+'/Scott_GPU/direction_capture_v1.json'),conflict]
    bindings+=original['worker_bindings']
    pb=save('CPU_plan_v1.json',dict(actual_plan_binding=bind(ACTUAL+'/execution_plan_v1.json'),raw_capture_binding=capture['raw_binding'],bindings=list({b['path']:b for b in bindings}.values())))
    owned(pb)
    receipt=p.read(NS+'/CPU_worker_review_v1.json')
    save('next_CPU_strict_GPU_read_partition_repair_scope_v1.json',dict(status='CPU_REPAIR_GPU_READ_BOUNDARY_BEFORE_ANY_NEW_RUN',
        input_bindings=[conflict,bind(NS+'/CPU_worker_review_v1.json'),receipt['details_binding'],bind('assets/gpu_read_manifest_e532_v1.py')],
        scope='Create new versioned runtime/plan. Install denied-open audit inside GPU arm before any scientific binding hashes; verify only allowed startup and postcheck inputs in GPU; move full GT/archived-output integrity to CPU parent before/after each GPU phase. Validate complete real read manifests, routes, unchanged model/direction/caps, STOP/deadline/cleanup and historical analytic replay. Preserve E531 STOP and label its Scott capture numeric-only, not a completed protocol. No automatic GPU retry or launch in CPU repair, no coefficient fit, new point or training.',
        new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0))
    print(json.dumps(dict(status='COMPLETE_E532_STOPPED_SCOTT_CPU_NUMERIC_REVIEW',protocol_admitted=False,new_GPU_calls=0)))


if __name__=='__main__':
    if sys.argv[1:]==['--cpu-worker']:worker()
    else:main()
