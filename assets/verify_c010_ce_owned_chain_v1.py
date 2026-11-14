"""C/E owned worker -> scorer -> owner METADATA integration only.

Children use saved C/E synthetic numbers, simulate the 96-task/40-monitor
receipts and never import numerical/model packages or read actual model data.
Generic Job lifecycle and the old A/B test suites are not re-run in isolation.
"""
from pathlib import Path
from dataclasses import asdict
import argparse
import copy
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_ce_contract import load_contract,protocol_sha,TERMS
from utils.c010_original_endpoint_driver import C,E,RECIPES,require
from utils.c010_es_owned_process import await_release,watchdog,bounded_json,file_binding,python_command,Identity
from utils.c010_ce_sealed_attempt import (ORIGIN,PROOF_FIELDS,read_binding,seal_stage,
    read_stage,validate_worker,owned_lifecycle,finalize,read_completion)
from assets.c010_ce_owned_runtime_v2 import run as disabled_run

SEED=ROOT/'logs/c010_ce_contract_checks_20261025/attempt1/synthetic_CE_evidence_v1.json'
SCENARIOS=('normal','control_unoptimized','world_regression','missing_capture','wrong_nonce','old_seal_schema',
           'scorer_failure','missing_metric_case','rewrite_predecessor_and_reseal',
           'post_completion_tamper','stop_worker','scorer_timeout')


def mutate_file(path,change):
    value=json.loads(path.read_text('utf8'));change(value)
    path.rename(path.with_name(path.name+'.before_injected_fault'))
    bounded_json(path,value)


def fixture_stage(stage,path,sha):
    if stage=='watchdog':
        bounded_json(path.parent/'watchdog_receipt_v1.json',watchdog(path,sha));return
    token=await_release(path,sha,stage);root=Path(token['output_dir']);plan=load_contract()
    require(token['comparison_namespace']=='c010_ce_model_free_v1' and token['protocol_sha256']==protocol_sha(plan)
            and token['origin']==ORIGIN,'Explicit C/E fixture owner token')
    options=read_binding(file_binding(root/'fixture_options_v1.json'),root)
    require(options['origin']==ORIGIN and options['scenario'] in SCENARIOS,'Explicit C/E metadata scenario')
    seed=read_binding(options['seed_binding'],root)
    require(seed['origin']==ORIGIN and seed['protocol_sha256']==protocol_sha(plan),'Original synthetic C/E seed identity')
    scenario=options['scenario'];outputs={};inputs={};error=None
    try:
        if stage=='worker':
            if scenario=='stop_worker':
                (root/'STOP').touch(exist_ok=False)
                while True:time.sleep(.1)
            r=copy.deepcopy(seed['runtime'])
            for t in r['tasks']:t['completed_elapsed']=0.  # simulated task clock, not actual field execution
            if scenario=='control_unoptimized':
                for m in r['monitors']:
                    if m['recipe']==C and m['step']==8 and m['kind']=='original_monitor':
                        m['values']=dict.fromkeys(TERMS,100/9);m['values']['final_loss']=100.
            worker=dict(schema='c010_ce_fixture_worker_v1',origin=ORIGIN,protocol_sha256=protocol_sha(plan),
                attempt_nonce=token['nonce'],status='SYNTHETIC_WORKER_COMPLETE',failure=None,capture_cases=32,label_content_reads=0,
                simulated_proof={k:r[k] for k in PROOF_FIELDS},simulated_tasks=r['tasks'],
                simulated_field_calls=r['actual_full_field_calls_including_recompute'],
                simulated_optimizer_updates=r['optimizer_updates'],simulated_update_attempts=r['update_attempts'],
                simulated_initializations=r['initializations'],simulated_monitors=r['monitors'],
                simulated_phase_seconds=dict.fromkeys(plan['limits']['phase_seconds'],0.),pending_optimizer_update=None)
            cases=[dict(recipe=recipe,endpoint_update=8,origin=ORIGIN,arrays_binding=None,
                    identity={k:row[k] for k in ('clip','seed','source_speaker_id','window_indices')})
                   for recipe in RECIPES for row in seed['recipes'][recipe]]
            if scenario=='missing_capture':cases.pop()
            bounded_json(root/'worker_result_v1.json',worker)
            bounded_json(root/'captures_v1.json',dict(schema='c010_ce_fixture_capture_index_v1',origin=ORIGIN,
                protocol_sha256=protocol_sha(plan),attempt_nonce=token['nonce'],cases=cases))
            outputs=dict(worker_result=root/'worker_result_v1.json',capture_index=root/'captures_v1.json')
        else:
            ws,worker,index=validate_worker(root,plan,token)
            inputs={k:ws['outputs'][k] for k in ('worker_result','capture_index')}
            inputs['worker_seal']=file_binding(root/'worker_seal_v1.json')
            if scenario=='scorer_timeout':
                bounded_json(root/'partial_scorer_v1.json',dict(origin=ORIGIN,status='WAITING_FOR_INJECTED_TIMEOUT'))
                while True:time.sleep(.1)
            if scenario=='scorer_failure':
                bounded_json(root/'partial_scorer_v1.json',dict(origin=ORIGIN,status='INJECTED_FAILURE'))
                raise ValueError('Injected C/E scoring failure')
            recipes=copy.deepcopy(seed['recipes'])
            if scenario=='world_regression':
                cost=next(iter(recipes[E][0]['candidate']['world_hand_errors']))
                recipes[E][0]['candidate']['world_hand_errors'][cost]=1.1
            if scenario=='missing_metric_case':recipes[E].pop()
            bounded_json(root/'ce_metrics_v1.json',dict(schema='c010_ce_fixture_metrics_v1',origin=ORIGIN,
                protocol_sha256=protocol_sha(plan),attempt_nonce=token['nonce'],status='SYNTHETIC_METRICS_ONLY',
                real_model_calls=0,real_optimizer_updates=0,recipes=recipes))
            outputs=dict(metrics=root/'ce_metrics_v1.json')
            if scenario=='rewrite_predecessor_and_reseal':
                mutate_file(root/'worker_result_v1.json',lambda x:x.update(label_content_reads=999))
                mutate_file(root/'worker_seal_v1.json',lambda x:x['outputs'].update(worker_result=file_binding(root/'worker_result_v1.json')))
                inputs['worker_result']=file_binding(root/'worker_result_v1.json')
                inputs['worker_seal']=file_binding(root/'worker_seal_v1.json')
                # Even a rehashed, internally consistent predecessor is not
                # the immutable version accepted earlier by the owner.
    except BaseException as exc:
        error=dict(type=type(exc).__name__,message=str(exc));raise
    finally:seal_stage(root,plan,token,stage,outputs,complete=error is None,inputs=inputs,error=error)
    if stage=='worker' and scenario in ('wrong_nonce','old_seal_schema'):
        key,value=('attempt_nonce','wrong_attempt') if scenario=='wrong_nonce' else ('schema','c010_es_stage_seal_v1')
        mutate_file(root/'worker_seal_v1.json',lambda x:x.update({key:value}))
    require(not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules),
            'Model-free C/E child imported numerical/model package')
    bounded_json(root/(stage+'_fixture_observation_v1.json'),dict(origin=ORIGIN,child=asdict(Identity.observe(os.getpid())),
        actual_model_calls=0,actual_optimizer_updates=0,numerical_model_packages_imported=False))


def main(out,selected=SCENARIOS):
    start=time.monotonic();out=out.resolve();out.mkdir(parents=True,exist_ok=False);plan=load_contract()
    prior=json.loads((ROOT/'logs/c010_ce_contract_20261025/final_handoff_v1.json').read_text('utf8'))
    b=next(x for x in prior['artifacts'] if Path(x['path']).resolve()==SEED.resolve())
    require(file_binding(SEED)==b,'Previous synthetic C/E seed changed')
    seed=json.loads(SEED.read_text('utf8'));require(seed['origin']==ORIGIN,'Only synthetic C/E seed')
    files=[ROOT/'utils/c010_ce_sealed_attempt.py',ROOT/'assets/c010_ce_owned_runtime_v2.py',Path(__file__).resolve()]
    code_bindings=[file_binding(p) for p in files]
    tests=[];attempts=[]
    try:disabled_run(out/'FORBIDDEN_REAL')
    except ValueError as exc:require('execution-disabled' in str(exc),'Wrong public-entry stop')
    else:raise AssertionError('Real entry ran')
    assert not (out/'FORBIDDEN_REAL').exists()
    tests.append(dict(name='real_CE_entry_stops_before_output_or_processes',passed=True))
    try:owned_lifecycle(out/'FORBIDDEN_ORIGIN',plan,'prospective_run',lambda *args:None,after_stage=lambda *args:None)
    except ValueError:pass
    else:raise AssertionError('Origin laundering ran')
    assert not (out/'FORBIDDEN_ORIGIN').exists()
    tests.append(dict(name='metadata_owner_rejects_real_origin_before_mkdir',passed=True))
    for scenario in selected:
        root=out/scenario
        def command(stage,path,sha):
            if not (path.parent/'fixture_options_v1.json').exists():
                bounded_json(path.parent/'fixture_seed_v1.json',seed)
                bounded_json(path.parent/'fixture_options_v1.json',dict(origin=ORIGIN,scenario=scenario,
                    seed_binding=file_binding(path.parent/'fixture_seed_v1.json')))
            return python_command(Path(__file__),['--fixture-stage',stage,'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
        def after(stage,folder,token):
            if stage=='worker':validate_worker(folder,plan,token)
            else:read_stage(folder,plan,token,'scorer')
        limits=dict(plan['limits'],worker_seconds=30.,watchdog_seconds=35.,owner_seconds=40.,
                    CPU_scoring_seconds=1. if scenario=='scorer_timeout' else 10.)
        error=None;complete=result=None
        try:
            token,life=owned_lifecycle(root,plan,ORIGIN,command,after_stage=after,limits=limits)
            complete,result=finalize(root,plan,token,life,ORIGIN)
        except ValueError as exc:error=str(exc)
        life=json.loads((root/'owner_lifecycle_v1.json').read_text('utf8'))
        assert life['resources_closed'] and life['remaining_job_PIDs']==[],(scenario,life)
        for stage in ('worker','scorer'):
            receipt_path=root/(stage+'_owner_receipt_v1.json')
            if receipt_path.exists():
                rec=json.loads(receipt_path.read_text('utf8'))
                assert rec['kernel_job_remaining']==[] and not Identity(**rec['child']).alive(),(scenario,rec)
        success=scenario in ('normal','control_unoptimized','world_regression','post_completion_tamper')
        if success:
            assert error is None,(scenario,error)
            assert complete['status']=='SYNTHETIC_COMPLETE_ONLY' and result['status']=='SYNTHETIC_TEST_ONLY'
            expected=('ENDPOINT_QUALIFIED_CONTROL_MANIPULATION_INCONCLUSIVE' if scenario=='control_unoptimized' else
                      'BENEFIT_WITH_REMAINING_REGRESSIONS_NO_PROMOTION' if scenario=='world_regression' else
                      'FINITE_SUPERVISION_PACKAGE_SUPPORT_UNEQUAL_COMPUTE')
            assert result['decision']==expected,(scenario,result['decision'])
            if scenario=='world_regression':assert result['recipes'][E]['gate_decision']=='REGRESSION_STOP'
            assert read_completion(root,plan,ORIGIN)==(complete,result)
            if scenario=='post_completion_tamper':
                mutate_file(root/'ce_decision_v1.json',lambda x:x.update(status='DEVELOPMENT_SCREEN_PASS_ONLY'))
                try:read_completion(root,plan,ORIGIN)
                except ValueError as exc:assert 'content changed' in str(exc)
                else:raise AssertionError('Changed published decision accepted')
        else:
            assert error and not (root/'attempt_completion_v1.json').exists(),(scenario,error)
            assert not (root/'ce_decision_v1.json').exists()
            if scenario in ('missing_capture','wrong_nonce','old_seal_schema','stop_worker'):
                assert not (root/'scorer_release_v1.json').exists()
            if scenario=='rewrite_predecessor_and_reseal':assert 'Owner-pinned' in error
            if scenario=='scorer_failure':assert (root/'partial_scorer_v1.json').exists()
            if scenario=='scorer_timeout':assert 'CPU scoring deadline' in error
            if scenario=='missing_metric_case':assert (root/'bundle_failure_v1.json').exists() and life['failure'] is None
        tests.append(dict(name='C_E_owned_chain_'+scenario,passed=True,error=error,
            simulated_quality_decision=None if result is None else result['decision']))
        attempts.append(dict(scenario=scenario,lifecycle_binding=file_binding(root/'owner_lifecycle_v1.json'),
            completion_published=complete is not None,completion_currently_valid=complete is not None and scenario!='post_completion_tamper',
            owned_job_empty=True,actual_model_calls=0,actual_optimizer_updates=0))
        print(json.dumps(dict(scenario=scenario,passed=True,error=error)),flush=True)
    for x in code_bindings+plan['source_bindings']:assert file_binding(x['path'])==x,x['path']
    assert not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules)
    report=dict(schema='c010_ce_model_free_owned_review_v1',status='C_E_SEALED_MODEL_FREE_CHAIN_PASS_REAL_EXECUTION_DISABLED',
        protocol_sha256=protocol_sha(plan),passed=len(tests),tests=tests,attempts=attempts,seconds=time.monotonic()-start,
        code_bindings=code_bindings,synthetic_seed_binding=b,whole_chain_scenarios=len(selected),selected_scenarios=list(selected),
        real_child_process_lifecycle_exercised=True,all_owned_jobs_empty=True,all_watcher_processes_reaped=True,
        actual_model_calls=0,actual_autodiff_calls=0,actual_optimizer_updates=0,real_checkpoint_or_bank_reads=0,
        real_labels_or_motion_arrays_read=0,model_or_tensor_packages_imported=False,old_suites_rerun=False,
        C_E_real_worker_and_array_scorer_executed=False,quality_of_real_motion_evaluated=False,
        producer_authenticated=False,execution_enabled=False,execution_ready=False,training_authorized=False,queued_actions=[])
    bounded_json(out/'offline_review_v1.json',report)
    print(json.dumps({k:report[k] for k in ('status','passed','whole_chain_scenarios','seconds')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path)
    p.add_argument('--scenarios',nargs='+',choices=SCENARIOS)
    p.add_argument('--fixture-stage',choices=('worker','scorer','watchdog'));p.add_argument('--token',type=Path);p.add_argument('--token-sha')
    a=p.parse_args()
    if a.fixture_stage:fixture_stage(a.fixture_stage,a.token,a.token_sha)
    else:
        require(a.out is not None,'Exclusive new output directory required');main(a.out,tuple(a.scenarios) if a.scenarios else SCENARIOS)
