# -*- coding: utf-8 -*-
"""Startup receipt and separately authorized root guard for the one-composite-output pilot."""
from pathlib import Path
import json,os,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e401_composite_vjp_v1 as p
SOURCE='assets/start_e401_composite_vjp_v1.py';COORD='logs/run_e401_composite_vjp_pipeline_20261018_v1.py'

def ready():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    review=p.load('prepared_review_v1.json');native=p.load('native_smoke_result_v1.json');plan=p.load('CPU_review_plan_v1.json')
    p.require(review['status']=='PASS_E401_CPU_SEED_SOURCE_AND_COST_PREPARATION' and review['real_admitted_output_seed_checked'] and review['new_model_calls']==0,'Actual E400 seed and frozen real executor source, no surrogate network test')
    clean=native['owned_cleanup'];p.require(native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP' and not native['errors'] and clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],'Real CPU nested Job/shared clock/kill and original handle closure')
    p.require(plan['expected_full_files']==21 and plan['expected_full_stream_bytes']==26215093632 and plan['CPU_seconds']==180 and protocol['watchdog_seconds']+plan['CPU_seconds']+protocol['cleanup_reserve_seconds']==900,'Shared900 includes CPU full21-file review and cleanup reserve')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Large original material identity; full SHA deferred to authorized runtime')
    for row in plan['existing20_files']:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'All20 original parameter map identities before run')
    p.require(not any((p.OUT/x).exists() for x in ('pipeline_deadline_v1.json','run_consumed_v1.json','user_authorization_v1.json','worker_result_v1.json','root_attempt_v1.json')),'CPU preparation has not authorized or attempted GPU')
    b=p.save('startup_acceptance_v1.json',dict(status='PASS_ONE_COMPOSITE_OUTPUT_STARTUP_CHECKS_GPU_NOT_STARTED',protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],native_smoke_binding=p.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'],prepared_review_binding=p.snapshot(p.NS+'/prepared_review_v1.json')['binding'],GPU_started=False,new_case_parameter_VJPs_not_measured=True,parameter_graph_and_GPU_resource_preflight_pending=True,shared_seconds=900,maximum_parameter_VJPs=1,new_parameter_points=0,correction_solves=0,training_authorized=False))
    print(json.dumps(dict(status='PASS_E401_STARTUP_READY_NO_GPU',binding=b)),flush=True)


def run_authorized():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol);auth=p.load('user_authorization_v1.json');ready_=p.load('startup_acceptance_v1.json')
    p.require(auth['scope']=='ONE_E346_COMPOSITE_OUTPUT_PARAMETER_VJPS_AND_CPU_TOTAL_900_SECONDS' and auth['direct_human_reply_confirmed'] is True and auth['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'] and auth['CPU_plan_binding']==p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'] and auth['orchestrator_binding']==p.snapshot(COORD)['binding'] and auth['startup_acceptance_binding']==p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding'],'Separate current human acceptance bound to concrete one-composite-output pilot and900sec')
    p.require(ready_['GPU_started'] is False and not (p.OUT/'root_attempt_v1.json').exists() and not (p.OUT/'pipeline_deadline_v1.json').exists(),'One unconsumed authorized pilot, no retry')
    p.save('root_attempt_v1.json',dict(authorization_binding=p.snapshot(p.NS+'/user_authorization_v1.json')['binding'],case_seconds=900,root_guard_seconds=910,root_guard_is_not_case_extension=True,automatic_retries=0))
    unused,unused,closer,unused=p.helpers();proc=None;closed=None;errors=[];began=time.monotonic()
    try:
        with (p.OUT/'root_coordinator_stdout.txt').open('xb') as out,(p.OUT/'root_coordinator_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/COORD),'--run'],cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=910)
        p.require(proc.returncode==0 and p.load('coordinator_result_v1.json')['status']=='PASS_ONE_E346_COMPOSITE_OUTPUT_PARAMETER_GPU_AND_CPU_WITHIN_900_SECONDS','Actual pilot and CPU review completed within shared900sec')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if proc is not None:
            if proc.poll() is None:proc.kill();proc.wait(timeout=5)
            closed=closer.close_original_popen_handle(proc);p.require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'Original coordinator process handle physically closed')
    b=p.save('root_coordinator_outcome_v1.json',dict(status='PASS_ONE_COMPOSITE_OUTPUT_ROOT_AND_HANDLE_CLOSED' if not errors else 'ONE_COMPOSITE_OUTPUT_ROOT_STOP',errors=errors,returncode=proc.returncode if proc else None,root_elapsed_seconds=time.monotonic()-began,original_coordinator_handle_close=closed,new_parameter_points=0,new_updates=0,automatic_retries=0,training_authorized=False))
    print(json.dumps(dict(status='PASS_E401_ROOT' if not errors else 'STOP_E401_ROOT',binding=b,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--ready']:ready()
    elif sys.argv[1:]==['--run-authorized']:sys.exit(run_authorized())
