"""Preserve the real failed attempt; repair receipt aliasing without another model call."""
from pathlib import Path
import ast,copy,json,os,sys,time,types,uuid

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v2 as previous
p=previous.p
NS=p.NS
SELF='assets/repair_e580_paired_receipt_alias_v1.py'
ORIGINAL_RUN='logs/e580_matched_recipe_pilot_20261020'
RETRY_RUN='logs/e580_matched_recipe_pilot_retry1_20261020'
NEW_ENTRY='assets/run_e580_matched_recipe_pilot_v3.py'


def exclusive_source(path,text):
    compile(text,path,'exec')
    with (ROOT/path).open('x',encoding='utf8',newline='\n') as stream:stream.write(text)
    return p.bind(path)


def main():
    p.c.framework_free();folder=ROOT/NS
    old_plan=p.read(NS+'/paired_pilot_launch_plan_v2.json')
    for binding in old_plan['input_bindings']:p.check(binding)
    actual=p.read(ORIGINAL_RUN+'/actual_outcome_v1.json')
    p.require(actual['status']=='STOP_INCOMPLETE_OR_UNPAIRED' and actual['actual_update_receipt_files']==1
        and not actual['automatic_retry'] and len(actual['phases'])==1,'Exactly the stopped authorized attempt')
    outcome=p.read(ORIGINAL_RUN+'/GPU_owned_outcome_v1.json')
    p.require(outcome['resources_closed'] and outcome['owned_cleanup']['job_empty'],'Actual GPU original handles closed')
    process=outcome['owned_cleanup']['popen_close']['original_process']
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    exit_fact=not_live(dict(pid=process['pid'],native_birth_100ns=process['native_create_time_100ns']))
    step=p.read(ORIGINAL_RUN+'/step_001_v1.json')
    p.require(step['recipe']=='x0' and step['smoke'] is True and not (ROOT/ORIGINAL_RUN/'GPU_result_v1.json').exists(),'One discarded x0 smoke, no completed paired pilot')
    old_source='assets/e580_paired_recipe_gpu_worker_v1.py'
    raw=(ROOT/old_source).read_text('utf8')
    original='if opt.fm_expression_condition == \'x0\': first_pair_records[key] = record'
    corrected='if opt.fm_expression_condition == \'x0\': first_pair_records[key] = dict(record)'
    p.require(raw.count(original)==1,'One exact alias assignment')
    newraw=raw.replace(original,corrected).replace('from assets import run_e580_matched_recipe_pilot_v1 as p',
        'from assets import run_e580_matched_recipe_pilot_v3 as current\np = current.p')
    # Preserve genuine production work, inputs, RNG seeds, optimizer and budgets.
    def scientific_tree(text):
        tree=ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node,ast.Assign) and any(isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name) and target.value.id=='first_pair_records' for target in node.targets):
                node.value=ast.Name(id='BOOKKEEPING_ONLY',ctx=ast.Load())
        tree.body=[node for node in tree.body if not (isinstance(node,ast.ImportFrom) and node.module=='assets')
            and not (isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='p' for t in node.targets))]
        return ast.dump(tree,include_attributes=False)
    p.require(scientific_tree(raw)==scientific_tree(newraw),'Only receipt ownership and namespace import changed')
    fields=('step','indices','input_hash','rng_before','rng_after','noise_time_prefix_hash')
    metadata={key:value for key,value in step.items() if key not in fields}
    def replay(text):
        tree=ast.parse(text)
        update=next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name=='update')
        branch=next(node for node in update.body if isinstance(node,ast.If) and ast.unparse(node.test)=="opt.fm_expression_condition == 'x0'")
        code=compile(ast.fix_missing_locations(ast.Module(body=[branch],type_ignores=[])),old_source,'exec')
        record={key:copy.deepcopy(step[key]) for key in fields};saved={};key=('smoke',0);opt=types.SimpleNamespace(fm_expression_condition='x0')
        environment=dict(opt=opt,first_pair_records=saved,key=key,record=record,p=p)
        exec(code,environment);aliased=saved[key] is record;record.update(copy.deepcopy(metadata))
        opt.fm_expression_condition='velocity';environment['record']={name:copy.deepcopy(step[name]) for name in fields}
        rejected=False
        try:exec(code,environment)
        except RuntimeError as exc:
            p.require(str(exc)=='Exact paired inputs/RNG/target/time/prefix','Exact receipt condition');rejected=True
        return dict(reference_is_same_mutated_object=aliased,identical_pre_metadata_record_rejected=rejected,
            added_reference_keys=sorted(set(saved[key])-set(fields)),actual_velocity_pairing_not_replayed=True)
    before,after=replay(raw),replay(newraw)
    p.require(before['reference_is_same_mutated_object'] and before['identical_pre_metadata_record_rejected']
        and not after['reference_is_same_mutated_object'] and not after['identical_pre_metadata_record_rejected']
        and not after['added_reference_keys'],'Actual-receipt CPU alias regression check')
    gpu_binding=exclusive_source('assets/e580_paired_recipe_gpu_worker_v2.py',newraw)
    scorer=(ROOT/'assets/e580_paired_recipe_score_worker_v1.py').read_text('utf8').replace(
        'from assets import run_e580_matched_recipe_pilot_v1 as p','from assets import run_e580_matched_recipe_pilot_v3 as current\np = current.p')
    score_binding=exclusive_source('assets/e580_paired_recipe_score_worker_v2.py',scorer)
    # Copy the tested actual owned lifecycle; only its selected worker filenames change.
    lifecycle=(ROOT/'assets/run_e580_matched_recipe_pilot_v1.py').read_text('utf8');tree=ast.parse(lifecycle)
    function=ast.get_source_segment(lifecycle,next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='owned'))
    p.require(function.count("+ '_worker_v1.py'")==1,'One fixed actual worker dispatch')
    function=function.replace("+ '_worker_v1.py'","+ '_worker_v2.py'")
    owned_source='''"""Original owned lifecycle; dispatch repaired receipt workers only."""
from pathlib import Path
import os,subprocess,time
from assets import run_e580_matched_recipe_pilot_v1 as p
ROOT=p.ROOT
c=p.c
require=p.require
clock=p.clock
save=p.save
bank_export=p.bank_export
SELF='assets/run_e580_matched_recipe_pilot_v3.py'
'''+function+'\n'
    owned_binding=exclusive_source('assets/e580_paired_recipe_owned_v2.py',owned_source)
    entry='''"""Repaired one-shot entry; default is CPU validation, no automatic retry."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v2 as previous
p=previous.p
p.RUN='logs/e580_matched_recipe_pilot_retry1_20261020'
p.PLAN=p.NS+'/paired_pilot_launch_plan_v3.json'
p.SELF='assets/run_e580_matched_recipe_pilot_v3.py'
from assets.e580_paired_recipe_owned_v2 import owned
p.owned=owned

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-only',action='store_true')
    parser.add_argument('--execute-with-human-training-authorization')
    parser.add_argument('--guard-worker',nargs=2)
    args=parser.parse_args()
    if args.guard_worker:p.guard_worker(*args.guard_worker)
    elif args.execute_with_human_training_authorization:sys.exit(0 if previous.execute(args.execute_with_human_training_authorization) else 1)
    else:print(json.dumps(p.validate(),ensure_ascii=False))
'''
    entry_binding=exclusive_source(NEW_ENTRY,entry)
    repair=p.save(folder,'actual_smoke_stop_and_CPU_receipt_repair_v1.json',dict(status='CPU_REPAIR_VERIFIED_REAL_GPU_PAIRING_STILL_UNTESTED',
        actual_outcome_binding=p.bind(ORIGINAL_RUN+'/actual_outcome_v1.json'),actual_smoke_receipt_binding=p.bind(ORIGINAL_RUN+'/step_001_v1.json'),
        old_GPU_worker_binding=p.bind(old_source),new_GPU_worker_binding=gpu_binding,old_case_replay=before,repaired_case_replay=after,
        actual_smoke_updates=1,actual_pilot_updates=0,actual_model_forward_calls_inferred_from_trace_and_bound_source=2,
        no_actual_second_arm_pair_record_saved=True,other_actual_pair_differences_not_ruled_out=True,
        scientific_program_unchanged=True,new_GPU_calls_for_repair=0,optimizer_updates_for_repair=0,
        original_worker_exit_verified=exit_fact,original_state_and_failed_attempt_preserved=True,automatic_retry=False))
    additions=[gpu_binding,score_binding,owned_binding,entry_binding,p.bind(SELF)]
    plan=dict(old_plan);plan.update(source_bindings=old_plan['source_bindings']+additions,
        input_bindings=old_plan['input_bindings']+additions+[repair],entry_source=NEW_ENTRY,
        supersedes=p.bind(NS+'/paired_pilot_launch_plan_v2.json'),run_namespace=RETRY_RUN,
        retry_authorization_required=True,actual_prior_attempt_updates=1)
    plan_binding=p.save(folder,'paired_pilot_launch_plan_v3.json',plan)
    from assets import run_e580_matched_recipe_pilot_v3 as current
    active=current.p;validated=active.validate();p.save(folder,'CPU_driver_validation_v3.json',validated)
    env=p.read(plan['environment_binding']['path']);guards=[]
    for mode in ('STOP','DEADLINE'):
        guard=folder/('paired_owner_v3_'+mode+'_guard');guard.mkdir(exist_ok=False)
        start=time.monotonic_ns()-(1799*10**9 if mode=='DEADLINE' else 0)
        token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+1800*10**9,executor_binding=p.bind(NEW_ENTRY))
        p.save(guard,'token_v1.json',token);result=active.owned(guard,'CPU',token,env,mode)
        p.require(not result['errors'] and result['resources_closed'],'Repaired entry actual guard closes')
        member=result['owned_cleanup']['popen_close']['original_process'];fact=p.read((guard/'guard_result_v1.json').relative_to(ROOT).as_posix())
        guards.append(dict(mode=mode,condition=fact['condition'],exit=not_live(dict(pid=member['pid'],native_birth_100ns=member['native_create_time_100ns']))))
    card=dict(p.read(NS+'/one_concrete_training_action_card_v2.json'))
    card.update(status='REPAIR_CPU_PREPARED_NEW_ONESHOT_AUTHORIZATION_REQUIRED',launch_plan_binding=plan_binding,
        current_authorization='FIRST_ATTEMPT_CONSUMED_NO_AUTOMATIC_RETRY',actual_prior_updates=1,
        command='.venv/Scripts/python.exe -B -X utf8 '+NEW_ENTRY+' --execute-with-human-training-authorization <new_human_retry_receipt.json>',
        supersedes=p.bind(NS+'/one_concrete_training_action_card_v2.json'),actual_smoke_pairing_after_repair_verified=False)
    card['receipt_fields']=dict(card['receipt_fields'],launch_plan_binding=plan_binding)
    card_binding=p.save(folder,'one_concrete_training_action_card_v3.json',card)
    p.save(folder,'current_handoff_and_readiness_v3.json',dict(status='REAL_ATTEMPT_STOPPED_CPU_RECEIPT_FIX_PREPARED',
        original_run_namespace=ORIGINAL_RUN,next_run_namespace=RETRY_RUN,current_entry=NEW_ENTRY,current_plan_binding=plan_binding,
        current_action_card_binding=card_binding,actual_original_smoke_updates=1,actual_original_pilot_updates=0,
        actual_owner_guards=guards,resources_closed=True,repaired_attempt_started=False,automatic_retry=False,
        next_action='A newly explicitly authorized one-shot repaired pilot; reuse original data/schedule/margins/caps, fresh same initialization; no continuation from discarded smoke'))
    p.require(not (ROOT/RETRY_RUN).exists(),'No retry launched')
    p.c.framework_free();print(json.dumps(dict(status='PASS_CPU_RECEIPT_ALIAS_REPAIR_AND_GUARDS',old_smoke_updates=1,pilot_updates=0,repair_GPU_calls=0,retry_started=False)))


if __name__=='__main__':main()
