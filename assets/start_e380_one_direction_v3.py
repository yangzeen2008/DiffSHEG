"""CPU startup acceptance and separately authorized single-direction launcher."""
from pathlib import Path
import ast,json,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e380_one_direction_v3 as p
SOURCE='assets/start_e380_one_direction_v3.py'


def ready():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    prepared=p.load('prepared_review_v1.json');native=p.load('native_smoke_result_v1.json');preflight=p.load('real_input_CPU_preflight_v1.json')
    for result in (prepared,native):
        clean=result['owned_cleanup'];p.require(not result['errors'] and clean['job_empty'] and clean['job_close']['closed']
            and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'],'Actual CPU Job/handles closed')
    p.require(prepared['status']=='PASS_E380_EXECUTOR_REAL_INPUTS_PREPARED_GPU_NOT_STARTED'
        and native['status']=='PASS_REAL_CPU_NESTED_JOB_SHARED_QPC_AND_HARD_STOP'
        and preflight['status']=='PASS_E380_REAL_INPUT_CPU_STARTUP_PREFLIGHT_ONLY'
        and preflight['full_original_material_SHAs_verified'] and preflight['original552_named_coordinates_verified']
        and preflight['actual_JVP_observations']==0 and preflight['expected_entries_independently_reviewed']==560,
        'Real full inputs and actual nested native containment checked; no real JVP claimed')
    for row in protocol['materials']:
        p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Real checked input identities unchanged')
        if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row))
    for row in protocol['protected']:p.verify(row)
    for source in (p.SOURCE,p.ADAPTER,p.COORD,p.REVIEW,SOURCE,'assets/one_direction_data_e380_v1.py'):ast.parse((ROOT/source).read_bytes())
    p.require(not any((p.OUT/n).exists() for n in ('pipeline_deadline_v1.json','user_authorization_v1.json','run_consumed_v1.json','direction_primal_and_tangent_v1.npz')),'Actual GPU authorization absent and case unconsumed')
    b=p.save('startup_acceptance_v1.json',dict(status='PASS_E380_ONE_DIRECTION_STARTUP_GPU_NOT_STARTED',
        protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],
        native_smoke_binding=p.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'],prepared_review_binding=p.snapshot(p.NS+'/prepared_review_v1.json')['binding'],
        real_input_preflight_binding=p.snapshot(p.NS+'/real_input_CPU_preflight_v1.json')['binding'],
        direction_index=0,parameter_directions=1,field_calls_per_network=800,shared_GPU_CPU_budget_seconds=600,
        real_JVP_compatibility_unverified=True,actual_runtime_and_peak_memory_unknown=True,GPU_started=False,
        explicit_future_actual_case_authorization_required=True,no_automatic20_batch=True,no_training=True))
    print(json.dumps(dict(status='PASS_E380_ONE_DIRECTION_STARTUP_READY_CPU_ONLY',binding=b)),flush=True)


def launch():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol,verify_sources=False);ready_=p.load('startup_acceptance_v1.json')
    p.require((p.OUT/'user_authorization_v1.json').exists() and not (p.OUT/'pipeline_deadline_v1.json').exists(),'Separate future actual authorization, one unconsumed total clock')
    auth=p.load('user_authorization_v1.json')
    p.require(auth['scope']==p.SCOPE and auth['direct_human_reply_confirmed'] is True
        and auth['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding']
        and auth['startup_acceptance_binding']==p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding']
        and auth['orchestrator_binding']==p.snapshot(p.COORD)['binding']
        and auth['CPU_plan_binding']==p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding']
        and ready_['status']=='PASS_E380_ONE_DIRECTION_STARTUP_GPU_NOT_STARTED','Explicit actual600sec single-direction scope; CPU-only continuation is insufficient')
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
    b=p.save('root_coordinator_outcome_v1.json',dict(status='PASS_E380_ROOT_AND_ORIGINAL_HANDLE_CLOSED' if not errors else 'E380_ROOT_STOP_NO_RETRY',
        errors=errors,original_coordinator_handle_close=closed,root_elapsed_seconds=time.monotonic()-began,
        case_budget_seconds=600,root_guard_is_not_a_case_deadline_extension=True,automatic_retries=0,new_updates=0))
    print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--ready']:ready()
    elif sys.argv[1:]==['--launch']:sys.exit(launch())
