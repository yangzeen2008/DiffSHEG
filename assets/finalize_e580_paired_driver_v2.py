"""Freeze corrected owner placement and current action card; CPU/actual process guards only."""
from pathlib import Path
import json,os,sys,time,uuid

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v2 as current
p=current.p
SELF='assets/finalize_e580_paired_driver_v2.py'


def main():
    p.c.framework_free();out=ROOT/p.NS
    old=p.read(p.NS+'/paired_pilot_launch_plan_v1.json')
    for binding in old['input_bindings']:p.check(binding)
    sources=[p.bind(source) for source in (p.SELF,SELF)]
    for binding in sources:compile((ROOT/binding['path']).read_text('utf8'),binding['path'],'exec')
    plan=dict(old);plan.update(source_bindings=old['source_bindings']+sources,input_bindings=old['input_bindings']+sources,
        entry_source=p.SELF,launch_revalidation_inside_original_owner=True,supersedes=p.bind(p.NS+'/paired_pilot_launch_plan_v1.json'))
    plan_binding=p.save(out,'paired_pilot_launch_plan_v2.json',plan)
    validated=p.validate();p.save(out,'CPU_driver_validation_v2.json',validated)
    guards=[];env=p.read(plan['environment_binding']['path'])
    for mode in ('STOP','DEADLINE'):
        folder=out/('paired_owner_v2_'+mode+'_guard');folder.mkdir(exist_ok=False)
        start=time.monotonic_ns()-(1799*10**9 if mode=='DEADLINE' else 0)
        token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+1800*10**9,executor_binding=p.bind(p.SELF))
        p.save(folder,'token_v1.json',token);result=p.owned(folder,'CPU',token,env,mode)
        p.require(not result['errors'] and result['resources_closed'],'Current exact owner guard resources closed')
        fact=p.read((folder/'guard_result_v1.json').relative_to(ROOT).as_posix());process=result['owned_cleanup']['popen_close']['original_process']
        from assets.audit_e273_single_real_field_precision_v1 import not_live
        exit_fact=not_live(dict(pid=process['pid'],native_birth_100ns=process['native_create_time_100ns']))
        guards.append(dict(mode=mode,condition=fact['condition'],original_process_exit_verified=exit_fact))
    card=dict(p.read(p.NS+'/one_concrete_training_action_card_v1.json'))
    card.update(launch_plan_binding=plan_binding,command='.venv/Scripts/python.exe -B -X utf8 '+p.SELF+' --execute-with-human-training-authorization <human_action_receipt.json>',
        supersedes=p.bind(p.NS+'/one_concrete_training_action_card_v1.json'),launch_revalidation_inside_original_owner=True)
    card['receipt_fields']=dict(card['receipt_fields'],launch_plan_binding=plan_binding)
    card_binding=p.save(out,'one_concrete_training_action_card_v2.json',card)
    p.save(out,'current_handoff_and_readiness_v2.json',dict(status='CPU_BANK_AND_DRIVER_PREPARED_MODEL_RUNTIME_NOT_YET_TESTED',
        current_entry=p.SELF,current_plan_binding=plan_binding,current_action_card_binding=card_binding,
        actual_owner_guards=guards,all_resources_closed=True,new_model_calls=0,new_GPU_calls=0,optimizer_updates=0,
        human_training_action_receipt_exists=False,actual_training_runtime_tested=False,
        next_action='One explicit human-requested paired training pilot, including resource admission and two genuine smokes; no further automatic diagnostic chain',
        heartbeat_policy='Do not infer optimizer-update authorization from generic continue/heartbeat. Preserve completed CPU preparation; do not generate repeated preparation stages.',
        earlier_v1_artifacts_retained=True))
    p.c.framework_free();print(json.dumps(dict(status='PASS_E580_CURRENT_V2_ENTRY_CPU_VALIDATED',actual_guards_closed=2,optimizer_updates=0)))


if __name__=='__main__':main()
