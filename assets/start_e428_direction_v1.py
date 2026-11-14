"""Ready receipt and explicitly authorized single reference-first root guard."""
from pathlib import Path
import json,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e428_direction_v1 as p
SOURCE='assets/start_e428_direction_v1.py';COORD='logs/run_e428_direction_pipeline_20261018_v1.py'

def ready():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol);pre=p.load('CPU_preflight_v1.json');out=p.load('CPU_preflight_outcome_v1.json');native=p.load('native_smoke_result_v1.json')
    p.require(pre['status']=='PASS_E428_REAL_HISTORICAL_PREFIX_AND_REFERENCE_REVIEW_PATHS' and out['status']=='PASS_E428_CPU_PREFLIGHT_RESOURCES_CLOSED' and not out['errors'] and pre['new_candidate_coordinates_materialized']==0,'Actual bounded historical probes; no fake new capture or candidate vector')
    for o in (out,native):
        clean=o['owned_cleanup'];p.require(clean['job_empty'] and clean['job_close']['closed'] and clean['popen_close']['physical_handle_closed'] and not clean['failure_facts'] and not o['errors'],'Real CPU owned Jobs/handles closed')
    p.require(native['descriptor']['wall_seconds']==2100 and native['descriptor']['schema']=='development_sampling_owned_qpc_clock_e414_2100_v1' and pre['actual2100_constructor_checked'],'Actual future35min descriptor, not a shortened substitute')
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original large input identity; runtime full SHA deferred')
    for row in p.load('CPU_reference_plan_v1.json')['parameter_maps']:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'All23 full map identities, not a full read')
    p.require(not any((p.OUT/x).exists() for x in ('user_authorization_v1.json','pipeline_deadline_v1.json','run_consumed_v1.json','request_v1.json','stable_parameter_reference_v1.json','signed_direction_materialization_v1.json','root_attempt_v1.json')),'No real case/ref/full direction/GPU authorization from CPU preparation')
    b=p.save('startup_acceptance_v1.json',dict(status='PASS_E428_REFERENCE_FIRST_STARTUP_GPU_NOT_STARTED',protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],reference_plan_binding=p.snapshot(p.NS+'/CPU_reference_plan_v1.json')['binding'],preflight_binding=p.snapshot(p.NS+'/CPU_preflight_v1.json')['binding'],preflight_outcome_binding=p.snapshot(p.NS+'/CPU_preflight_outcome_v1.json')['binding'],native_smoke_binding=p.snapshot(p.NS+'/native_smoke_result_v1.json')['binding'],shared_seconds=2100,actual_reference_and_JVP_not_run=True,GPU_started=False,maximum_JVPs=1,new_parameter_points=0,new_solves=0,training_authorized=False))
    print(json.dumps(dict(status='PASS_E428_STARTUP_READY_NO_GPU',binding=b)),flush=True)

def prelaunch_resources():
    import ctypes,shutil
    result=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
    values=[v.strip() for v in result.stdout.strip().split(',')]
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    memory=Memory();memory.length=ctypes.sizeof(memory);ok=ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory));disk=shutil.disk_usage(ROOT).free
    passed=result.returncode==0 and len(values)==3 and values[:2]==[p.UUID,p.GPU_NAME] and int(values[2])>=10240 and ok and memory.available>=16<<30 and disk>=16<<30
    return dict(status='PASS_PRELAUNCH_RESOURCES' if passed else 'WAIT_RESOURCES_ATTEMPT_UNCONSUMED',passed=bool(passed),gpu_stdout=result.stdout,gpu_stderr=result.stderr,free_host_bytes=memory.available,free_disk_bytes=disk,GPU_started=False,reference_started=False)


def launch():
    p.common.framework_free();p.check(p.load('protocol_v1.json'));a=p.load('user_authorization_v1.json')
    p.require(a['scope']==p.SCOPE and a['direct_human_reply_confirmed'] and a['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'] and a['CPU_plan_binding']==p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'] and a['reference_plan_binding']==p.snapshot(p.NS+'/CPU_reference_plan_v1.json')['binding'] and a['orchestrator_binding']==p.snapshot(COORD)['binding'] and a['startup_acceptance_binding']==p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding'],'Standing human authorization bound to of concrete35min case')
    inventory=prelaunch_resources()
    if not inventory['passed']:print(json.dumps(inventory),flush=True);return 2
    p.save('prelaunch_resource_inventory_v1.json',inventory)
    p.require(not (p.OUT/'root_attempt_v1.json').exists(),'One case, no automatic retry');p.save('root_attempt_v1.json',dict(case_seconds=2100,root_guard_seconds=2110,root_guard_not_case_extension=True,authorization_binding=p.snapshot(p.NS+'/user_authorization_v1.json')['binding'],automatic_retries=0))
    unused,unused,closer,unused=p.helpers();proc=None;closed=None;errors=[];began=time.monotonic()
    try:
        with (p.OUT/'root_stdout.txt').open('xb') as out,(p.OUT/'root_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/COORD),'--run'],cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW);proc.wait(timeout=2110)
        p.require(proc.returncode==0 and p.load('coordinator_result_v1.json')['status']=='PASS_E428_REFERENCE_FIRST_JVP31_AND_PROTECTION_WITHIN2100','Actual three-stage case passed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if proc is not None:
            if proc.poll() is None:proc.kill();proc.wait(timeout=5)
            closed=closer.close_original_popen_handle(proc);p.require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'Original coordinator handle physically closed')
    b=p.save('root_coordinator_outcome_v1.json',dict(status='PASS_E428_ROOT_AND_HANDLE_CLOSED' if not errors else 'STOP_E428_ROOT_NO_RETRY',errors=errors,returncode=proc.returncode if proc else None,original_coordinator_handle_close=closed,root_elapsed_seconds=time.monotonic()-began,new_parameter_points=0,new_solves=0,new_updates=0,automatic_retries=0,training_authorized=False))
    print(json.dumps(dict(binding=b,errors=errors)),flush=True);return int(bool(errors))

if __name__=='__main__':
    if sys.argv[1:]==['--ready']:ready()
    elif sys.argv[1:]==['--launch']:sys.exit(launch())
    else:print('DESCRIBE_ONLY_NO_GPU_AUTHORIZATION')
