"""CPU startup acceptance and separately authorized single-direction launcher."""
from pathlib import Path
import ast,json,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e392_direction_v1 as p
SOURCE='assets/start_e392_direction_v1.py'


def ready():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    ready_=p.load('startup_acceptance_v1.json')
    p.require(ready_['status']=='PASS_E392_ONE_DIRECTION_STARTUP_GPU_NOT_STARTED' and ready_['direction_index']==p.DIRECTION_INDEX,'Frozen CPU-only individual case readiness')
    p.require(ready_['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'] and ready_['native_smoke_binding']==p.snapshot(p.BATCH_NS+'/native_smoke_result_v1.json')['binding'],'Same actual batch CPU/native readiness, not a fabricated individual smoke')
    p.require(not (p.OUT/'pipeline_deadline_v1.json').exists() and not (p.OUT/'run_consumed_v1.json').exists(),'Individual case unconsumed')
    print(json.dumps(dict(status='PASS_E392_INDIVIDUAL_CPU_STARTUP_VIEW',direction_index=p.DIRECTION_INDEX)),flush=True)


def launch():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol,verify_sources=False);ready_=p.load('startup_acceptance_v1.json')
    p.require((p.OUT/'user_authorization_v1.json').exists() and not (p.OUT/'pipeline_deadline_v1.json').exists(),'Separate future actual authorization, one unconsumed total clock')
    auth=p.load('user_authorization_v1.json')
    p.require(auth['scope']==p.SCOPE and auth['direct_human_reply_confirmed'] is True
        and auth['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding']
        and auth['startup_acceptance_binding']==p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding']
        and auth['orchestrator_binding']==p.snapshot(p.COORD)['binding']
        and auth['CPU_plan_binding']==p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding']
        and ready_['status']=='PASS_E392_ONE_DIRECTION_STARTUP_GPU_NOT_STARTED','Explicit actual600sec single-direction scope; CPU-only continuation is insufficient')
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
    b=p.save('root_coordinator_outcome_v1.json',dict(status='PASS_E392_ROOT_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'E392_ROOT_STOP_NO_RETRY',
        errors=errors,original_coordinator_handle_close=closed,root_elapsed_seconds=time.monotonic()-began,
        case_budget_seconds=600,root_guard_is_not_a_case_deadline_extension=True,automatic_retries=0,new_updates=0))
    print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--ready']:ready()
    elif sys.argv[1:]==['--launch']:sys.exit(launch())
