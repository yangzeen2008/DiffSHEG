"""CPU startup acceptance and separately authorized single-direction launcher."""
from pathlib import Path
import ast,json,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e404_direction_v1 as p
SOURCE='assets/start_e404_direction_v1.py'


def ready():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol);review=p.load('prepared_review_v1.json');native=p.load('native_smoke_result_v1.json');plan=p.load('CPU_review_plan_v1.json')
    p.require(review['status']=='PASS_E404_EXECUTOR_REAL_INPUTS_PREPARED_GPU_NOT_STARTED' and not review['errors'] and not review['GPU_started'],'Actual real-output CPU preflight passed, new GPU direction remains unmeasured')
    clean=review['owned_cleanup'];p.require(clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],'CPU preflight original Job and handle closed')
    clean=native['owned_cleanup'];p.require(native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP' and not native['errors'] and clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],'Actual nested CPU lifecycle hard stop and closure')
    p.require(plan['preflight_full_map_reads']==0 and protocol['watchdog_seconds']+protocol['CPU_seconds']+protocol['cleanup_reserve_seconds']==600 and protocol['direction_sign']==-1 and protocol['direction_index']==20,'Concrete single600sec case with negative sign and full original protections')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original large input identity; full SHA deferred to actual case')
    p.require(not any((p.OUT/name).exists() for name in ('user_authorization_v1.json','root_attempt_v1.json','pipeline_deadline_v1.json','run_consumed_v1.json','request_v1.json','worker_result_v1.json','signed_direction_materialization_v1.json')),'CPU preparation has not issued GPU authorization or materialized a new direction')
    b=p.save('startup_acceptance_v1.json',dict(status='PASS_E404_ONE_DIRECTION_STARTUP_GPU_NOT_STARTED',direction_index=20,protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],native_smoke_binding=p.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'],prepared_review_binding=p.snapshot(p.NS+'/prepared_review_v1.json')['binding'],GPU_started=False,new_direction_materialized=False,actual_new_direction_JVP_unmeasured=True,shared_seconds=600,field_cap=800,parameter_VJPs=0,new_parameter_points=0,new_updates=0,training_authorized=False))
    print(json.dumps(dict(status='PASS_E404_STARTUP_READY_NO_GPU',binding=b)),flush=True)


def launch():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol,verify_sources=False);ready_=p.load('startup_acceptance_v1.json')
    p.require((p.OUT/'user_authorization_v1.json').exists() and not (p.OUT/'pipeline_deadline_v1.json').exists() and not (p.OUT/'root_attempt_v1.json').exists(),'Separate future actual authorization, one unconsumed total clock')
    auth=p.load('user_authorization_v1.json')
    p.require(auth['scope']==p.SCOPE and auth['direct_human_reply_confirmed'] is True
        and auth['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding']
        and auth['startup_acceptance_binding']==p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding']
        and auth['orchestrator_binding']==p.snapshot(p.COORD)['binding']
        and auth['CPU_plan_binding']==p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding']
        and ready_['status']=='PASS_E404_ONE_DIRECTION_STARTUP_GPU_NOT_STARTED','Explicit actual600sec single-direction scope; CPU-only continuation is insufficient')
    p.save('root_attempt_v1.json',dict(authorization_binding=p.snapshot(p.NS+'/user_authorization_v1.json')['binding'],case_seconds=600,root_guard_seconds=610,automatic_retries=0))
    unused,unused,closer,support=p.helpers();proc=None;closed=None;errors=[];began=time.monotonic()
    try:
        with (p.OUT/'root_coordinator_stdout.txt').open('xb') as out,(p.OUT/'root_coordinator_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/p.COORD),'--run'],cwd=ROOT,
                stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            proc.wait(timeout=610)
        p.require(proc.returncode==0 and p.load('coordinator_result_v1.json')['status']=='PASS_ONE_REAL_DIRECTION_AND_CPU_WITHIN_600_SECONDS','Actual one direction and CPU complete in total600sec')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if proc is not None:
            if proc.poll() is None:proc.kill();proc.wait(timeout=5)
            closed=closer.close_original_popen_handle(proc)
            p.require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'Original coordinator handle physically closed')
    b=p.save('root_coordinator_outcome_v1.json',dict(status='PASS_E404_ROOT_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'E404_ROOT_STOP_NO_RETRY',
        errors=errors,original_coordinator_handle_close=closed,root_elapsed_seconds=time.monotonic()-began,
        case_budget_seconds=600,root_guard_is_not_a_case_deadline_extension=True,automatic_retries=0,new_updates=0))
    print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--ready']:ready()
    elif sys.argv[1:]==['--launch']:sys.exit(launch())
