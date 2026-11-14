"""Bind startup receipts and own one accepted, bounded real-point validation."""
from pathlib import Path
import ast,datetime,json,os,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e346_joint55_fixed_point_v1 as p
SOURCE='assets/start_e346_fixed_point_v1.py';COORD='logs/run_e346_joint55_fixed_point_pipeline_20261018_v1.py'

def ready():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol);export=p.load('materialization_review_v1.json');outcome=p.load('materialization_outcome_v1.json');smoke=p.load('native_smoke_result_v1.json');prepared=p.load('prepared_review_v1.json')
    p.require(outcome['original_process_closed'] and not outcome['errors'] and export['all49_original_full_SHAs_verified'] and export['saved_vector_full_readback_SHA_verified'],'Full fixed export, readback and CPU handle closed')
    p.require(export['correction_norm']<=export['original_radius'] and export['max_physical_linear_violation']<=1e-10 and export['linear_bounds_are_E345_shifted_padded_scenario'] and abs(export['old_direction_projection']-1)<1e-8,'Actual signed-scenario55 rows, projection and original radius verified')
    p.require(prepared['status']=='PASS_FIXED_POINT_EXECUTOR_AND_NATIVE_CPU_GATES_PREPARED' and prepared['original_CPU_preflight_handle_close']['physical_handle_closed'],'Actual old-output native gate preflight and original CPU handle closed')
    clean=smoke['owned_cleanup'];p.require(smoke['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP' and not smoke['errors'] and clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],'Actual CPU-only nested stop/clock certificate')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for path in (p.SOURCE,COORD,'assets/audit_e346_joint55_fixed_point_v1.py','assets/signed_response_review_e346_v1.py',SOURCE):ast.parse((ROOT/path).read_bytes())
    p.require(not any((p.OUT/x).exists() for x in ('pipeline_deadline_v1.json','user_authorization_v1.json','run_consumed_v1.json')),'Unconsumed single case')
    b=p.save('startup_acceptance_v1.json',dict(status='PASS_FIXED_POINT_STARTUP_CHECKS_GPU_NOT_STARTED',protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],native_smoke_binding=p.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'],prepared_review_binding=p.snapshot(p.NS+'/prepared_review_v1.json')['binding'],candidate_binding=export['candidate']['binding'],GPU_started=False,actual_new_point_quality_not_evaluated=True,shared_GPU_CPU_budget_seconds=600,anchor_forwards=1,fixed_new_point_forwards=1,field_calls_per_network=1600,no_training=True))
    print(json.dumps(dict(status='PASS_E346_STARTUP_READY',binding=b)),flush=True)

def launch():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol);ready_=p.load('startup_acceptance_v1.json');p.require(not (p.OUT/'user_authorization_v1.json').exists() and not (p.OUT/'pipeline_deadline_v1.json').exists(),'Once-only accepted validation')
    p.save('user_authorization_v1.json',dict(scope='ONE_JOINT55_FIXED_POINT_ANCHOR_PARITY_AND_CPU_600_SECONDS',human_reply='好按方案进行',direct_human_reply_confirmed=True,accepted_proposal='One fixed point, bounded GPU validation, complete CPU acceptance; no training. Latest reply follows the E345 completion proposal.',budget_origin='Conservative600sec cap selected within the accepted bounded single-point action, matching the prior successful single-point protocol; not a verbatim numerical quote from the human.',recorded_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],startup_acceptance_binding=p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding'],orchestrator_binding=p.snapshot(COORD)['binding'],candidate_binding=ready_['candidate_binding'],new_parameter_points_authorized=1,new_QP_solves_authorized=0,new_VJPs_authorized=0,optimizer_updates_authorized=0,automatic_retries_authorized=0,subsequent_candidates_authorized=False))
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
