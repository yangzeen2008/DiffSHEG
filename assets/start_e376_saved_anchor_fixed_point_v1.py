"""Bind startup receipts and own one accepted, bounded real-point validation."""
from pathlib import Path
import ast,datetime,json,os,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e376_saved_anchor_fixed_point_v1 as p
SOURCE='assets/start_e376_saved_anchor_fixed_point_v1.py';COORD='logs/run_e376_saved_anchor_fixed_point_pipeline_20261018_v1.py'

def ready():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol);from assets import materialize_e374_current28_candidate_v1 as exporter
    export=exporter.load('materialization_review_v1.json');outcome=exporter.load('materialization_outcome_v1.json');smoke=p.load('native_smoke_result_v1.json');prepared=p.load('prepared_review_v1.json')
    p.require(outcome['original_process_closed'] and not outcome['errors'] and export['all21_original_full_input_SHAs_verified'] and export['all22_saved_readback_full_SHAs_verified'] and export['all20_named_parameter_map_digests_verified'],'Exact fixed20 coefficients full export/readback and original CPU closure')
    p.require(export['original_source_Double_hash']==protocol['derived_encoder_hash'] and export['E346_anchor_hash']==protocol['temporary_anchor_hash'] and export['unique_candidate_state_hash']==protocol['candidate_state_hash'] and export['actual_runtime_parameter_dtype']=='torch.float64' and not export['Float32_cast_used'],'Exact immutable original/E346/unique Float64 candidate identities; no new solve or scaling')
    for row in protocol['materials']:
        p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Stable material identity; actual full SHA required in future owned worker')
        if row['binding']['bytes']<4<<20:p.verify({k:row[k] for k in ('binding','identity')})
    p.require(prepared['status']=='PASS_FIXED_POINT_EXECUTOR_AND_NATIVE_CPU_GATES_PREPARED' and prepared['original_CPU_preflight_handle_close']['physical_handle_closed'],'Actual old-output native gate preflight and original CPU handle closed')
    clean=smoke['owned_cleanup'];p.require(smoke['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP' and not smoke['errors'] and clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],'Actual CPU-only nested stop/clock certificate')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for path in (p.SOURCE,COORD,'assets/audit_e376_saved_anchor_fixed_point_v1.py','assets/current28_native_gate_e375_v1.py',SOURCE):ast.parse((ROOT/path).read_bytes())
    p.require(not any((p.OUT/x).exists() for x in ('pipeline_deadline_v1.json','user_authorization_v1.json','run_consumed_v1.json')),'Unconsumed single case')
    p.require(protocol['point_order']==['fixed_candidate'] and protocol['field_cap']==800 and protocol['candidate_output_saved_before_post_forward_hashes'] and protocol['deadline_and_STOP_checks_every_hash_callback'],'One unchanged candidate only, immediate unadmitted durable capture, full deadline/STOP checks')
    b=p.save('startup_acceptance_v1.json',dict(status='PASS_FIXED_POINT_STARTUP_CHECKS_GPU_NOT_STARTED',protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],native_smoke_binding=p.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'],prepared_review_binding=p.snapshot(p.NS+'/prepared_review_v1.json')['binding'],candidate_binding=export['candidate']['binding'],GPU_started=False,actual_new_point_quality_not_evaluated=True,shared_GPU_CPU_budget_seconds=600,anchor_forwards=0,verified_archived_E346_anchor_reused=True,prior_anchor_parity_binding=protocol['prior_anchor_parity_binding'],fixed_new_point_forwards=1,field_calls_per_network=800,no_training=True))
    print(json.dumps(dict(status='PASS_E376_STARTUP_READY',binding=b)),flush=True)

def launch():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol);ready_=p.load('startup_acceptance_v1.json');p.require((p.OUT/'user_authorization_v1.json').exists() and not (p.OUT/'pipeline_deadline_v1.json').exists(),'Separate future human authorization and unconsumed single validation')
    authorization=p.load('user_authorization_v1.json')
    p.require(authorization['direct_human_reply_confirmed'] is True and authorization['scope']=='ONE_E376_SAVED_ANCHOR_FIXED_POINT_AND_CPU_600_SECONDS' and authorization['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'] and authorization['candidate_binding']==ready_['candidate_binding'],'A separate future accepted single-point GPU scope must already be recorded; CPU preparation does not authorize execution')
    unused,unused,closer,support=p.helpers();proc=None;closed=None;errors=[];began=time.monotonic()
    try:
        with (p.OUT/'root_coordinator_stdout.txt').open('xb') as out,(p.OUT/'root_coordinator_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/COORD),'--run'],cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=610)
        p.require(proc.returncode==0 and p.load('coordinator_result_v1.json')['status']=='PASS_ONE_FIXED_POINT_AND_CPU_WITHIN_600_SECONDS','Actual single point and CPU completed in shared600sec')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.kill();proc.wait(timeout=5)
            closed=closer.close_original_popen_handle(proc);p.require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'Original coordinator handle physically closed')
    b=p.save('root_coordinator_outcome_v1.json',dict(status='PASS_FIXED_POINT_ROOT_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'FIXED_POINT_ROOT_STOP',errors=errors,returncode=proc.returncode if proc else None,root_elapsed_seconds=time.monotonic()-began,original_coordinator_handle_close=closed,case_budget_seconds=600,root_guard_is_not_a_case_deadline_extension=True,automatic_retries=0,new_updates=0))
    print(json.dumps(dict(status='PASS_ROOT_SINGLE_POINT' if not errors else 'STOP_ROOT_SINGLE_POINT',binding=b,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--ready']:ready()
    elif sys.argv[1:]==['--launch']:sys.exit(launch())
