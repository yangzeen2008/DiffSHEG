"""CE2-only migration branches and two owned metadata integration attempts.

Observed-counter examples below are fictional JSON explicitly marked as test
fixtures. No observed run, authorization, optimizer or physical metric is made.
Old test suites and old process scenarios are not replayed.
"""
from pathlib import Path
import argparse
import ast
import copy
import json
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_ce2_contract import load_candidate,source_checks,require_start,claim_start,protocol_sha,CORE_FIELDS
from utils.c010_ce_contract import load_contract as historical
from utils.c010_ce2_evaluation import evaluate,SCHEMA
from utils.c010_ce2_owner import owned_stages,finalize,terminal_counter_fields
from utils.c010_ce2_consumer import audit_completion
from utils.c010_ce2_stages import _worker_stage,_scorer_stage
from utils.c010_es_owned_process import await_release,watchdog,bounded_json,file_binding,python_command,Identity,WindowsJob
from utils.c010_ce_live_outputs import LiveResourceGuard
from utils.c010_ce_sealed_attempt import read_binding
from assets.c010_ce2_owner_v1 import run as public_owner
from assets.c010_ce2_runtime_v1 import worker as public_worker,scorer as public_scorer
from assets.verify_c010_ce_production_owner_v1 import IntegrationPorts
from assets.verify_c010_ce_production_stages_v1 import FakeInputs
from utils.c010_original_endpoint_driver import E,require

SEED=ROOT/'logs/c010_ce_contract_checks_20261025/attempt1/synthetic_CE_evidence_v1.json'


class CE2Ports(IntegrationPorts):
    def capture(self,*args,**kwargs):
        m=super().capture(*args,**kwargs);m['schema']='c010_ce2_endpoint_capture_v1';return m


def child(stage,path,sha):
    if stage=='watchdog':bounded_json(path.parent/'watchdog_receipt_v1.json',watchdog(path,sha));return
    t=await_release(path,sha,stage);root=Path(t['output_dir']);p=load_candidate(t['protocol_file'])
    require(t['origin']=='synthetic_fixture' and t['comparison_namespace']=='c010_ce2_v1','CE2 fixture child only')
    options=read_binding(file_binding(root/'fixture_options_v1.json'),root);seed=read_binding(options['seed'],root)
    require(seed['origin']=='synthetic_fixture','Only saved synthetic numeric seed')
    if options['scenario']=='regression':
        k=next(iter(seed['recipes'][E][0]['candidate']['world_hand_errors']));seed['recipes'][E][0]['candidate']['world_hand_errors'][k]=1.1
    job=WindowsJob(t['job_name'],open_existing=True);guard=LiveResourceGuard(t,job);last=[float('-inf')]
    try:
        def check():
            require(time.monotonic()<t['worker_deadline'] and not (root/'STOP').exists(),'CE2 fixture deadline / STOP')
            if time.monotonic()-last[0]>=.25:guard.sample('worker_deadline');last[0]=time.monotonic()
        ports=CE2Ports(seed,None)
        with patch('utils.c010_es_bound_inputs.BoundInputs',FakeInputs):
            if stage=='worker':_worker_stage(p,t,ports,check=check,cancelled=lambda:(root/'STOP').exists())
            else:_scorer_stage(p,t,ports,check=check)
        require(not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules),'Metadata child package isolation')
    finally:job.close()


def function_ast(path,name):
    return next(n for n in ast.parse((ROOT/path).read_text('utf8')).body if isinstance(n,ast.FunctionDef) and n.name==name)


def main(out,protocol=None):
    out=out.resolve();out.mkdir(parents=True,exist_ok=False);p=load_candidate(protocol);source_checks(p);old=historical();checks=[]
    def passed(name,**kw):checks.append(dict(name=name,passed=True,**kw))
    assert all(p[k]==old[k] for k in CORE_FIELDS) and protocol_sha(p)!=protocol_sha(old)
    assert p['execution_enabled'] is p['execution_ready'] is p['training_authorized'] is False
    passed('independent_candidate_identity_all_reviewed_science_and_budgets_preserved_disabled')
    # Exact numeric/control AST conservation, no old suite execution.
    for name in ('_runtime','control_readout'):
        assert ast.dump(function_ast('utils/c010_ce_evaluation.py',name),include_attributes=False)==ast.dump(function_ast('utils/c010_ce2_evaluation.py',name),include_attributes=False)
    a=next(n for n in function_ast('utils/c010_ce_evaluation.py','evaluate').body if isinstance(n,ast.Try))
    b=next(n for n in function_ast('utils/c010_ce2_evaluation.py','evaluate').body if isinstance(n,ast.Try))
    assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
    passed('numeric_runtime_rules_control_check_and_quality_decision_AST_unchanged')
    for name,fn,args in (
        ('owner',public_owner,(out/'FORBIDDEN_OWNER',)),('worker',public_worker,(out/'DO_NOT_READ_TOKEN',None)),
        ('scorer',public_scorer,(out/'DO_NOT_READ_TOKEN',None)),('claim',claim_start,(p,None))):
        try:fn(*args)
        except ValueError as exc:assert 'disabled' in str(exc)
        else:raise AssertionError('Disabled CE2 entry ran: '+name)
        assert not (out/'FORBIDDEN_OWNER').exists() and not (out/'DO_NOT_READ_TOKEN').exists()
        passed('disabled_'+name+'_before_output_or_authorization_or_token')
    prior=json.loads((ROOT/'logs/c010_ce_contract_20261025/final_handoff_v1.json').read_text('utf8'))
    sb=next(b for b in prior['artifacts'] if Path(b['path']).resolve()==SEED.resolve());assert file_binding(SEED)==sb
    seed=json.loads(SEED.read_text('utf8'));payload=copy.deepcopy(seed)
    payload.update(schema=SCHEMA,protocol_sha256=protocol_sha(p),validation_fixture=True)
    d=evaluate(payload,p);assert d['status']=='SYNTHETIC_TEST_ONLY' and d['execution_admitted'] is False and d['decision']=='FINITE_SUPERVISION_PACKAGE_SUPPORT_UNEQUAL_COMPUTE'
    passed('CE2_fixture_evaluation_preserves_control_and_gain_decision_without_admission')
    def observed_shape():
        x=copy.deepcopy(payload);x['origin']='prospective_run'
        x['runtime'].update(counter_kind='observed',real_model_calls=153824,real_optimizer_updates=16)
        return x
    obs=observed_shape();d=evaluate(obs,p)
    assert d['decision']=='FINITE_SUPERVISION_PACKAGE_SUPPORT_UNEQUAL_COMPUTE' and d['status']=='SYNTHETIC_TEST_ONLY'
    assert d['validation_fixture'] is True and d['execution_admitted'] is False
    passed('explicitly_fictional_observed_receipt_shape_reaches_new_evaluator_not_real_certificate',fictional_claimed_calls=153824)
    x=observed_shape();x.pop('validation_fixture');d=evaluate(x,p)
    assert d['status']=='PROSPECTIVE_RECORD_CHECK_ONLY_NOT_ADMITTED' and d['execution_admitted'] is False
    passed('read_only_observed_format_classification_never_authorizes_disabled_candidate')
    for name,modify in (
        ('old_schema',lambda x:x.update(schema=seed['schema'])),
        ('old_protocol',lambda x:x.update(protocol_sha256=seed['protocol_sha256'])),
        ('observed_zero_counter',lambda x:x['runtime'].update(real_model_calls=0)),
        ('observed_missing_update',lambda x:x['runtime'].update(real_optimizer_updates=15)),
        ('observed_simulated_counter_kind',lambda x:x['runtime'].update(counter_kind='simulated'))):
        x=observed_shape();modify(x);d=evaluate(x,p)
        assert d['decision']=='INCOMPLETE_OR_RUNTIME_STOP' and d['status']=='SYNTHETIC_TEST_ONLY'
        passed('new_observed_record_rejects_'+name)
    shape=dict(counter_kind='observed',real_model_calls=153824,real_optimizer_updates=16)
    fields=terminal_counter_fields('prospective_run',shape)
    assert fields['actual_model_calls']==153824 and fields['actual_optimizer_updates']==16 and fields['status']=='OWNED_PROSPECTIVE_COMPLETE'
    passed('pure_terminal_field_mapping_preserves_fictional_nonzero_counts_not_published_completion')
    try:terminal_counter_fields('synthetic_fixture',shape)
    except ValueError:pass
    else:raise AssertionError('Observed-shaped values rebranded as synthetic zeros')
    passed('terminal_mapping_rejects_counter_origin_mismatch')
    try:require_start(p,dict(path='DO_NOT_READ_AUTH',bytes=1,sha256='0'*64))
    except ValueError as exc:assert 'disabled' in str(exc)
    else:raise AssertionError('Disabled flags bypassed')
    passed('no_authorization_access_or_start_from_supplied_binding_while_disabled')
    # A distinct source-bound file is readable without editing historical/default
    # protocols. It stays disabled and is never used to start real work.
    alternate=out/'alternate_disabled_protocol.json';q=copy.deepcopy(p);q['protocol_file']=str(alternate)
    bounded_json(alternate,q);assert load_candidate(alternate)==q
    assert load_candidate()==p
    passed('explicit_alternate_version_path_supported_without_editing_default_or_history')
    # Only the new CE2 schema combination is exercised; no old eight-case suite.
    attempt_bindings=[]
    fixture_code=[file_binding(Path(__file__)),file_binding(ROOT/'assets/verify_c010_ce_production_owner_v1.py'),
                  file_binding(ROOT/'assets/verify_c010_ce_production_stages_v1.py')]
    for scenario in ('normal','regression'):
        folder=out/('owned_'+scenario)
        def command(stage,path,sha):
            if not (path.parent/'fixture_options_v1.json').exists():
                bounded_json(path.parent/'fixture_seed_v1.json',seed)
                bounded_json(path.parent/'fixture_options_v1.json',dict(scenario=scenario,seed=file_binding(path.parent/'fixture_seed_v1.json')))
            return python_command(Path(__file__),['--stage',stage,'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
        tok,life=owned_stages(folder,p,'synthetic_fixture',command,fixture_seconds=(20.,25.,30.),fixture_code_bindings=fixture_code)
        c,d=finalize(folder,p,tok,life)
        assert c['schema']=='c010_ce2_completion_v1' and c['status']=='SYNTHETIC_COMPLETE_ONLY'
        assert c['actual_model_calls']==c['actual_optimizer_updates']==0 and c['quality_of_real_motion_evaluated'] is False
        assert audit_completion(folder,p,'synthetic_fixture')==(c,d)
        if scenario=='regression':assert d['recipes'][E]['gate_decision']=='REGRESSION_STOP'
        else:assert d['decision']=='FINITE_SUPERVISION_PACKAGE_SUPPORT_UNEQUAL_COMPUTE'
        assert life['resources_closed'] and life['remaining_job_PIDs']==[]
        for binding in life['stage_receipts'].values():
            rec=read_binding(binding,folder);assert not Identity(**rec['child']).alive()
        attempt_bindings.append(file_binding(folder/'production_lifecycle_v1.json'))
        passed('new_CE2_protocol_stage_owner_consumer_chain_'+scenario,status=d['status'],decision=d['decision'])
        print(json.dumps(dict(scenario=scenario,passed=True)),flush=True)
    source_checks(p)
    assert not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules)
    report=dict(schema='c010_ce2_offline_migration_review_v1',status='CE2_THREE_MIGRATION_ITEMS_IMPLEMENTED_OFFLINE_PASS_EXECUTION_DISABLED',
        passed=len(checks),checks=checks,protocol_sha256=protocol_sha(p),historical_protocol_sha256=protocol_sha(old),
        explicit_observed_receipt_examples_are_fictional_test_data=True,observed_example_has_no_owned_completion=True,
        source_bound_enabled_protocol_or_authorization_created=False,real_execution_enabled=False,
        actual_model_calls=0,actual_autodiff_calls=0,actual_optimizer_updates=0,real_checkpoint_or_bank_reads=0,
        real_labels_or_motion_arrays_read=0,physical_metric_math_executed=False,old_suites_rerun=False,
        new_owned_metadata_attempts=2,actual_child_processes=6,all_owned_jobs_empty=True,watchdogs_reaped=True,
        lifecycle_bindings=attempt_bindings,synthetic_numeric_seed_binding=sb,code_binding=file_binding(Path(__file__)),queued_actions=[])
    bounded_json(out/'offline_review_v1.json',report)
    print(json.dumps({k:report[k] for k in ('status','passed','new_owned_metadata_attempts','actual_model_calls','actual_optimizer_updates')}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path);p.add_argument('--protocol',type=Path)
    p.add_argument('--stage',choices=('worker','scorer','watchdog'));p.add_argument('--token',type=Path);p.add_argument('--token-sha');a=p.parse_args()
    if a.stage:child(a.stage,a.token,a.token_sha)
    else:
        require(a.out is not None,'Exclusive CE2 review output');main(a.out,a.protocol)
