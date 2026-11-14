"""Use standing human authorization for the single prepared E425 case, no retry."""
from pathlib import Path
import ast,ctypes,json,os,shutil,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e425_composite23_vjp_v1 as p
SOURCE='assets/execute_e426_composite23_vjp_v1.py';FINAL='assets/finalize_e426_actual_composite23_vjp_v1.py'
COORD='logs/run_e425_composite23_vjp_pipeline_20261018_v1.py'

def main():
    p.common.framework_free();protocol=p.load('protocol_v1.json');plan=p.load('CPU_review_plan_v1.json');summary=p.load('execution_summary_20261018_v1.json');ready=p.load('startup_acceptance_v1.json');p.check(protocol)
    p.require(summary['status']=='PASS_E425_FULL_NETWORK23_EXECUTOR_AND_STABLE22_DIRECTION_CPU_PREPARATION_NO_GPU' and ready['status']=='PASS_ONE_COMPOSITE23_OUTPUT_STARTUP_CHECKS_GPU_NOT_STARTED','Accepted concrete CPU preparation complete')
    for key,name in [('protocol_binding','protocol_v1.json'),('CPU_plan_binding','CPU_review_plan_v1.json'),('startup_binding','startup_acceptance_v1.json'),('independent_review_binding','independent_preparation_review_v1.json'),('preflight_binding','CPU_preflight_v1.json'),('preflight_outcome_binding','CPU_preflight_outcome_v1.json'),('native_stop_binding','native_smoke_result_v1.json')]:p.require(summary[key]==p.snapshot(p.NS+'/'+name)['binding'],'Frozen startup receipt: '+key)
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']:
        if row['binding']['bytes']<4<<20:p.verify(dict(binding=row['binding'],identity=row['identity']))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Large input identity only before bounded runtime')
    for row in plan['existing22_files']:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Existing22 map identities')
    p.require(not any((p.OUT/n).exists() for n in ('STOP.json','root_attempt_v1.json','pipeline_deadline_v1.json','run_consumed_v1.json','user_authorization_v1.json','worker_result_v1.json')),'Single fresh launch, no retry')
    for path in (SOURCE,FINAL):ast.parse((ROOT/path).read_bytes())
    inv=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10);gpu=[v.strip() for v in inv.stdout.strip().split(',')]
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    m=Memory();m.length=ctypes.sizeof(m);ok=ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));disk=shutil.disk_usage(ROOT).free
    passed=inv.returncode==0 and gpu[:2]==[p.UUID,p.GPU_NAME] and int(gpu[2])>=10240 and ok and m.available>=16<<30 and disk>=16<<30
    fact=dict(status='PASS_PRELAUNCH_RESOURCE_GUARD' if passed else 'WAIT_RESOURCES_NO_LAUNCH_CONSUMED',gpu_stdout=inv.stdout,gpu_stderr=inv.stderr,free_host_bytes=m.available,free_disk_bytes=disk,required_free_GPU_MiB=10240,required_free_host_bytes=16<<30,required_free_disk_bytes=16<<30,model_loaded=False,GPU_started=False)
    if not passed:print(json.dumps(fact),flush=True);return 2
    rb=p.save('E426_prelaunch_resources_v1.json',fact)
    auth=p.save('user_authorization_v1.json',dict(scope='ONE_E346_COMPOSITE23_OUTPUT_PARAMETER_VJPS_AND_CPU_TOTAL_2100_SECONDS',direct_human_reply_confirmed=True,standing_duration_instruction='不要再问我了，多少分钟都允许',current_continuation='按方案继续推进主线',authorization_interpretation='Execute exactly the prepared single23-term real parameter VJP and22 stable adjoints/cleanup, no repeated duration question. No direction/point/solve/training/retry/follow-on.',protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],orchestrator_binding=p.snapshot(COORD)['binding'],startup_acceptance_binding=p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding'],launcher_binding=p.snapshot(SOURCE)['binding'],finalizer_binding=p.snapshot(FINAL)['binding'],prelaunch_resource_binding=rb,total_case_seconds=2100,automatic_retries=0,new_parameter_points=0,new_updates=0,training_authorized=False))
    print(json.dumps(dict(status='START_ONE_E425_FIXED23_VJP_AND_STABLE22_REVIEW',authorization_binding=auth)),flush=True)
    from assets.start_e425_composite23_vjp_v1 import run_authorized
    code=run_authorized()
    if code:return code
    from assets.finalize_e426_actual_composite23_vjp_v1 import main as finalize
    finalize();return 0

if __name__=='__main__':sys.exit(main())
