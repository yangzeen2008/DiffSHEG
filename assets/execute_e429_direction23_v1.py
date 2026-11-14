# coding: utf-8
"""Use standing human acceptance once, only when unchanged resources pass."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e428_direction_v1 as p
from assets.start_e428_direction_v1 import prelaunch_resources,launch
SOURCE='assets/execute_e429_direction23_v1.py';FINAL='assets/finalize_e429_actual_direction23_v1.py';COORD='logs/run_e428_direction_pipeline_20261018_v1.py'

def main():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol);summary=p.load('execution_summary_20261018_v1.json')
    p.require(summary['status']=='PASS_E428_REFERENCE_FIRST_DIRECTION23_EXECUTOR_CPU_ADMITTED_NO_GPU','Accepted concrete preparation complete')
    for key,name in [('protocol_binding','protocol_v1.json'),('CPU_plan_binding','CPU_review_plan_v1.json'),('reference_plan_binding','CPU_reference_plan_v1.json'),('startup_binding','startup_acceptance_v1.json'),('independent_review_binding','independent_reference_first_preparation_review_v1.json'),('preflight_binding','CPU_preflight_v1.json'),('preflight_outcome_binding','CPU_preflight_outcome_v1.json'),('native_stop_binding','native_smoke_result_v1.json')]:p.require(summary[key]==p.snapshot(p.NS+'/'+name)['binding'],'Frozen preparation receipt: '+key)
    for row in protocol['sources']+protocol['protected']:p.verify(row)
    for row in protocol['materials']+p.load('CPU_reference_plan_v1.json')['parameter_maps']:
        if row['binding']['bytes']<4<<20:p.verify(p.clean_row(row))
        else:p.require(p.common.identity(p.common.plain(ROOT/row['binding']['path']))==row['identity'],'Original large inputs unchanged; full hashes in inclusive reference/worker')
    p.require(not any((p.OUT/name).exists() for name in ('STOP.json','user_authorization_v1.json','root_attempt_v1.json','pipeline_deadline_v1.json','stable_parameter_reference_v1.json','request_v1.json','worker_result_v1.json')),'One unconsumed case, no automatic retry')
    for name in (SOURCE,FINAL):ast.parse((ROOT/name).read_text('utf8'))
    inventory=prelaunch_resources()
    if not inventory['passed']:print(json.dumps(inventory),flush=True);return 2
    rb=p.save('E429_prelaunch_resources_v1.json',inventory)
    ab=p.save('user_authorization_v1.json',dict(scope=p.SCOPE,direct_human_reply_confirmed=True,standing_duration_instruction='不要再问我了，多少分钟都允许',current_continuation='按方案继续推进主线',authorization_interpretation='One frozen reference-first real JVP31/full protection/certificate review/cleanup, no point/solve/VJP/update/training/retry/follow-on.',protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],reference_plan_binding=p.snapshot(p.NS+'/CPU_reference_plan_v1.json')['binding'],orchestrator_binding=p.snapshot(COORD)['binding'],startup_acceptance_binding=p.snapshot(p.NS+'/startup_acceptance_v1.json')['binding'],launcher_binding=p.snapshot(SOURCE)['binding'],finalizer_binding=p.snapshot(FINAL)['binding'],prelaunch_resource_binding=rb,total_case_seconds=2100,automatic_retries=0,new_parameter_points=0,new_updates=0,training_authorized=False))
    print(json.dumps(dict(status='START_ONE_REFERENCE_FIRST_DIRECTION23_JVP31',authorization_binding=ab)),flush=True)
    code=launch()
    if code:return code
    from assets.finalize_e429_actual_direction23_v1 import admit,publish
    publish(*admit());return 0

if __name__=='__main__':sys.exit(main())
