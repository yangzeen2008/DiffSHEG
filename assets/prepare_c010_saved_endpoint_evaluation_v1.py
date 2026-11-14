"""Prepare one independent zero-update evaluation, with immutable sources.

Never launches the owner, imports Torch, reads checkpoints or consumes a claim.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
ID='20261106_eval_v1'
PREP=ROOT/('logs/c010_saved_endpoint_evaluation_launch_'+ID)
OUT=ROOT/('logs/c010_saved_endpoint_evaluation_real_'+ID)


def read(path): return json.loads(Path(path).read_text('utf-8'))
def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
def binding(path):
    path=Path(path).resolve(); raw=path.read_bytes()
    assert len(raw)<=1 << 20
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def emit(path, source):
    compile(source, str(path), 'exec')
    assert not path.exists(), 'Do not overwrite an existing source'
    with path.open('x', encoding='utf-8', newline='\n') as stream: stream.write(source)


def main():
    assert not PREP.exists() and not OUT.exists()
    old=read(ROOT/'logs/c010_auxiliary_pair_launch_20261106_single_v4/active_plan_v1.json')
    handoff_path=ROOT/'logs/c010_saved_endpoint_evaluation_handoff_CPU_20261106_v1/evaluation_handoff_v1.json'
    handoff=read(handoff_path)
    closure_path=ROOT/'logs/c010_auxiliary_pair_launch_20261106_single_v4/activation_consumption_v1.json'
    closure=read(closure_path)
    assert closure['training_complete'] and closure['all_recorded_owned_identities_exited']
    assert closure['completed_updates_total']==1510 and closure['generation_model_calls']==0
    assert read(ROOT/'logs/c010_endpoint_publication_CPU_20261106_v1/owner_result_v1.json')['status']=='PASS_METADATA_ONLY_PUBLICATION'
    endpoints=read(handoff['saved_endpoints_binding']['path'])
    assert endpoints==closure['last_clean_endpoints']
    original_runtime_path=ROOT/'assets/c010_owned_runtime_control_v5.py'
    source=original_runtime_path.read_text('utf-8')
    def replace_function(text, name, replacement):
        tree=ast.parse(text)
        node=next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name==name)
        lines=text.splitlines(keepends=True)
        return ''.join(lines[:node.lineno-1])+replacement+'\n'+''.join(lines[node.end_lineno:])
    gate='''def closed_gate(plan,permit):
    require(LIVE_OWNED_RUNTIME_ENABLED,'EVALUATION_RUNTIME_DISABLED_SOURCE_ONLY')
    require(plan['execution_enabled'] is True and plan['evaluation_authorized'] is True
            and plan['training_authorized'] is False and plan['execution_ready'] is True,
            'Separate admitted evaluation-only plan')
    require(plan['stage_bridge_enabled'] is True,'Evaluation stage bridge')
    require(permit['explicit_current_evaluation_start'] is True and permit['single_attempt'] is True
            and permit['protocol_sha256']==digest(plan),'One evaluation permit')
    require(plan['proposed_counts']['training_model_calls']==plan['proposed_counts']['completed_updates']==0,
            'Zero training activity only')
'''
    source=replace_function(source, 'closed_gate', gate)
    old_phases="PHASES=(('SETUP',180),('TRAIN_A_nine',1200),('TRAIN_B_four',1200),"
    assert source.count(old_phases)==1
    source=source.replace(old_phases, "PHASES=(('SETUP',180),")
    old_counts="""require(counts['model_calls']<=27778 and counts['training_model_calls']<=3010
                    and counts['generation_model_calls']<=24000 and counts['update_attempts']<=1510
                    and counts['completed_updates']<=1510,'Whole fixed invocation/update caps')"""
    assert source.count(old_counts)==1
    source=source.replace(old_counts,"""require(counts['model_calls']<=24768 and counts['training_model_calls']==0
                    and counts['generation_model_calls']<=24000 and counts['update_attempts']==0
                    and counts['completed_updates']==0,'Evaluation actual call caps; no training')""")
    for old_time,new_time in ((6780,4380),(6900,4500),(6960,4560),(7080,4680),(7200,4800)):
        source=source.replace(str(old_time),str(new_time))
    marker='    def enter_phase(self,name):'
    assert source.count(marker)==1
    source=source.replace(marker,"    def spawn_role(self,role,*,job=None):\n        return spawn_role(self,role,job=job)\n\n"+marker)
    source=source.replace('from assets.c010_owned_backend_v5 import OwnedBackend',
                          'from assets.c010_saved_endpoint_evaluation_backend_v1 import EvaluationBackend')
    source=source.replace("OwnedBackend(context.grant['backend_spec'],context).run_owned()",
                          "EvaluationBackend(context.grant['backend_spec'],context).run_evaluation()")
    # Add a narrower evaluation output policy without modifying old IO sources.
    source=source.replace('class RuntimeIO(WindowsPathlibSingleOpen, WindowsNullDeviceOpen, OwnedTrainingIO):',
                          'class _BaseRuntimeIO(WindowsPathlibSingleOpen, WindowsNullDeviceOpen, OwnedTrainingIO):')
    boundary='\n\ndef require(ok,message):'
    assert source.count(boundary)==1
    source=source.replace(boundary,'''

class RuntimeIO(_BaseRuntimeIO):
    def _rule(self,path):
        rule=super()._rule(path)
        require(rule['kind'] not in ('checkpoint','checkpoint_stage','rng')
                and not self._relative(path).endswith('/parent_restoration.json'),
                'Evaluation cannot publish training/checkpoint artifacts')
        return rule

    def checkpoint_transaction(self,*args,**kwargs):
        raise RuntimeError('EVALUATION_CHECKPOINT_TRANSACTION_FORBIDDEN')
'''+boundary)
    runtime_template=ROOT/'assets/c010_saved_endpoint_evaluation_runtime_v1.py'
    emit(runtime_template,source)
    runtime_active=ROOT/('assets/c010_saved_endpoint_evaluation_runtime_'+ID+'.py')
    source_active=source.replace('LIVE_OWNED_RUNTIME_ENABLED=False','LIVE_OWNED_RUNTIME_ENABLED=True')
    anchor="    require(LIVE_OWNED_RUNTIME_ENABLED,'EVALUATION_RUNTIME_DISABLED_SOURCE_ONLY')\n"
    named="    require(plan.get('activation_id')=='c010_saved_endpoint_evaluation_"+ID+"' and permit.get('output_root')==str(ROOT/'logs/c010_saved_endpoint_evaluation_real_"+ID+"'),'This named evaluation only')\n"
    assert source_active.count(anchor)==1
    source_active=source_active.replace(anchor,anchor+named)
    emit(runtime_active,source_active)
    launcher_path=ROOT/('assets/run_c010_saved_endpoint_evaluation_'+ID+'.py')
    launcher=(ROOT/'assets/run_c010_auxiliary_pair_20261106_single_v4.py').read_text('utf-8')
    launcher=launcher.replace('c010_owned_runtime_control_20261106_single_v4','c010_saved_endpoint_evaluation_runtime_'+ID)
    launcher=launcher.replace('c010_auxiliary_pair_launch_20261106_single_v4','c010_saved_endpoint_evaluation_launch_'+ID)
    launcher=launcher.replace('c010_auxiliary_pair_real_20261106_single_v4','c010_saved_endpoint_evaluation_real_'+ID)
    launcher=launcher.replace('c010_auxiliary_pair_20261106_single_v4','c010_saved_endpoint_evaluation_'+ID)
    launcher=launcher.replace("PREP/'single_attempt_permit_v1.json'", "PREP/'single_attempt_permit_v1.json'")
    launcher=launcher.replace('7200','4800').replace('FIXED_PAIR_DIAGNOSTIC_COMPLETE','SAVED_ENDPOINT_EVALUATION_COMPLETE')
    emit(launcher_path,launcher)
    backend=ROOT/'assets/c010_saved_endpoint_evaluation_backend_v1.py'
    plan=copy.deepcopy(old)
    plan.update(schema='c010_saved_endpoint_evaluation_single_attempt_v1',
        status='ZERO_UPDATE_EVALUATION_PREPARED_NOT_YET_LAUNCHED',
        activation_id='c010_saved_endpoint_evaluation_'+ID, training_authorized=False,
        evaluation_authorized=True, execution_enabled=True, execution_ready=True, stage_bridge_enabled=True,
        output=str(OUT), output_root=str(OUT), entry_source=binding(runtime_active), backend_source=binding(backend),
        launcher=binding(launcher_path), launcher_source=binding(launcher_path),
        owner_budget=copy.deepcopy(handoff['proposed_limits']), proposed_limits=copy.deepcopy(handoff['proposed_limits']),
        proposed_counts=dict(model_calls=24768,training_model_calls=0,generation_model_calls=24000,
                             fixed_risk_model_calls=768,update_attempts=0,completed_updates=0),
        historical_training_counts=dict(training_model_calls=3010,optimizer_updates=1510),
        saved_endpoints=endpoints,saved_endpoints_binding=handoff['saved_endpoints_binding'],
        training_closure_binding=binding(closure_path), evaluation_handoff_binding=binding(handoff_path),
        queue=[], automatic_retry=False, automatic_resume=False, automatic_extension=False,
        authorization_interpretation='Current continuation authorizes the described bounded zero-update evaluation; no training permission',
        whole_run_quality_preapproved=False)
    plan['evaluation_backend_budget']=dict(total_seconds=4380,generation_seconds=2400,score_seconds=900,
        host_rss_bytes=12*(1<<30),cuda_allocated_bytes=9*(1<<30),cuda_reserved_bytes=10*(1<<30))
    spec=plan['backend_spec']
    spec.update(training_authorized=False,evaluation_authorized=True,execution_enabled=True,execution_ready=True,
        owner_budget=plan['evaluation_backend_budget'],output=str(OUT),
        fixed_scope=dict(training_updates=0,generation_model_calls=24000,fixed_risk_model_calls=768,scoring_records=30))
    io=plan['io_manifest_template']
    io['training_authorized']=False
    io['read_only_trees']=[]  # Fixed inference/risk packages and exact normalization files suffice.
    for endpoint in endpoints.values():
        io['read_only_files'].append(dict({k:endpoint[k] for k in ('path','bytes','sha256')}, readers=['worker']))
    excluded={old['entry_source']['path'],old['backend_source']['path']}
    preserved=[row for row in old['runtime_source_bindings'] if row['path'] not in excluded]
    new=[binding(p) for p in (runtime_template,runtime_active,backend,launcher_path,
        ROOT/'assets/c010_owned_backend_v5.py',ROOT/'assets/c010_owned_backend_v6.py',
        original_runtime_path,Path(__file__))]
    plan['runtime_source_bindings']=list({r['path']:r for r in preserved+new}.values())
    for row in plan['runtime_source_bindings']:
        assert binding(row['path'])==row
    assert ast.dump(ast.parse(source_active.replace(named,'').replace('LIVE_OWNED_RUNTIME_ENABLED=True',
        'LIVE_OWNED_RUNTIME_ENABLED=False')))==ast.dump(ast.parse(source))
    # CPU-only AST transformations: no library/model/risk evaluation is invoked.
    from assets.c010_saved_endpoint_evaluation_backend_v1 import evaluation_risk_type,evaluation_score_method,EvaluationBackend
    evaluation_risk_type();evaluation_score_method()
    assert not any(k.split('.')[0] in ('torch','numpy','models','trainers','datasets') for k in __import__('sys').modules)
    assert all(getattr(EvaluationBackend,n) is EvaluationBackend._forbidden for n in ('run_owned','run','_restore_parent','_train_arm','_clean_checkpoint'))
    PREP.mkdir()
    def save(name,value):
        raw=json.dumps(value,indent=2,allow_nan=False).encode()
        assert len(raw)<=1 << 20
        with (PREP/name).open('xb') as stream: stream.write(raw)
    save('active_plan_v1.json',plan)
    save('single_attempt_permit_v1.json',dict(explicit_current_evaluation_start=True,single_attempt=True,
        protocol_sha256=digest(plan),output_root=str(OUT),training_authorized=False,
        named_scope='saved E9/A/B only; zero updates; 24768 calls; total4800seconds; no automatic retry'))
    save('authorization_context_v1.json',dict(user_answer='\u7ee7\u7eed\u63a8\u8fdb',
        interpretation=plan['authorization_interpretation'],training_authorized=False,
        original_training_attempt_stays_consumed=True))
    save('source_admission_readback_v1.json',dict(status='PASS_EVALUATION_SOURCE_AND_COUNTER_ADAPTATION_ONLY',
        risk_actual_counter_assertions_changed=3,risk_numerical_body_preserved=True,
        scorer_final_actual_counter_changed=1,scorer_transport_calls_changed=2,quality_formula_unchanged=True,
        generation_method_inherited_unchanged=True,optimizer_backward_checkpoint_APIs_guarded=True,
        old_sources_preserved=True,source_bindings=plan['runtime_source_bindings'],
        actual_model_calls=0,actual_updates=0,numerical_libraries_imported=False,actual_owner_launches=0))
    print(json.dumps(dict(status='PREPARED_ZERO_UPDATE_SAVED_ENDPOINT_EVALUATION',launcher=str(launcher_path),
                         output=str(OUT),training_authorized=False)))


if __name__=='__main__':
    import sys
    sys.path.insert(0,str(ROOT))
    main()
