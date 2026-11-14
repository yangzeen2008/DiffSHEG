"""Resolve disabled C7 source-chain metadata and review declarations only.

No output run, token, owner, backend instance, IO hook, numerical library,
process, hardware query, array decode, checkpoint read or evaluator call.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'logs/c010_C7_source_chain_CPU_20261107_v1'
PROTOCOL=ROOT/'logs/c010_C7_protocol_join_CPU_20261107_v1/disabled_protocol_v1.json'
OLD_PLAN=ROOT/'logs/c010_auxiliary_pair_launch_20261106_single_v4/active_plan_v1.json'
OLD_ROOT=ROOT/'logs/c010_saved_endpoint_evaluation_real_20261106_eval_v2'


def bind(path):
    raw=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    OUT.mkdir(exist_ok=False)
    source_paths=[ROOT/p for p in ('assets/c010_c7_execution_adapters_v1.py',
        'assets/c010_c7_execution_backend_v1.py','assets/c010_c7_runtime_v1.py',
        'assets/consume_c010_c7_quality_v1.py','utils/c010_c7_quality_join_v1.py')]
    inputs=[bind(p) for p in source_paths+[PROTOCOL,OLD_PLAN,OLD_ROOT/'quality_consumer_manifest.json',
        OLD_ROOT/'quality_decision/consumer_status.json']]
    save('scope_v1.json',dict(status='SOURCE_DECLARATION_REVIEW_ONLY',
        source_bindings=inputs,backend_instances=0,owner_or_child_invocations=0,
        numerical_method_calls=0,old_recovery_and_interface_tests_repeated=False))
    try:
        from assets import c010_c7_execution_adapters_v1 as A
        from assets import c010_c7_runtime_v1 as Runtime
        from assets import c010_c7_execution_backend_v1 as Execution
        from assets import consume_c010_c7_quality_v1 as Consumer
        from utils import c010_auxiliary_bundle_prepare_v1 as C
        from utils import c010_auxiliary_bundle_quality_v1 as Q
        from utils import c010_c7_quality_join_v1 as J
        protocol=read(PROTOCOL);old=read(OLD_PLAN)
        hand=read(Path(protocol['reference_handoff_binding']['path']))
        stub=SimpleNamespace(reference_receipts=hand['generation_receipts'])
        methods,adapter_audits=A.methods(stub)
        namespace,control_audits=Runtime.runtime_namespace(protocol)
        assert set(methods)=={'generate','bundles','risk_type','score','run'}
        assert namespace['closed_gate'] is Runtime.closed_gate and namespace['LIVE_OWNED_RUNTIME_ENABLED'] is False
        assert Runtime.LIVE_C7_RUNTIME_ENABLED is False
        assert namespace['PHASES']==tuple((p['name'],p['seconds']) for p in protocol['proposed_budget']['stages'])
        # Pure declaration inventory only; this PID is never used for a process.
        io_class=next(cls for cls in namespace['RuntimeIO'].__mro__ if cls.__name__=='OwnedTrainingIO')
        rule_function=io_class.__init__.__globals__['output_rules']
        declared=rule_function(old['io_manifest_template']['archived_source_names'],123456)
        assert all(not p.startswith(('A_nine/','B_four/')) for p in declared)
        assert sum(p.endswith('.tar') for p in declared)==5
        assert sum(p.startswith('captures/') and p.endswith('.npz') for p in declared)==10
        assert sum(p.startswith('metrics/') and p.endswith('.json') for p in declared)==10
        assert 'fixed_risk/rows_014.json' in declared and 'fixed_risk/rows_015.json' not in declared
        assert all('comparisons_'+name+'_all_cost_differences_000.json' in
                   {Path(p).name for p in declared} for name in ('C7_vs_E9','C7_vs_A','C7_vs_B'))
        spec=copy.deepcopy(old['backend_spec'])
        spec.update(training_authorized=False,execution_enabled=False,execution_ready=False,
            evaluation_authorized=False,owner_budget=None,output=None,queue=[],automatic_retry=False,
            runtime_backend=bind(ROOT/'assets/c010_c7_execution_backend_v1.py'),
            quality_consumer=bind(ROOT/'assets/consume_c010_c7_quality_v1.py'),
            quality_evaluator=bind(ROOT/'utils/c010_c7_quality_join_v1.py'))
        spec['fixed_scope']=dict(arms=['C7_group'],train_windows=38468,epochs_per_arm=5,
            updates_per_arm=755,common_LR=2e-5,train_model_calls_per_arm=1505,
            generation_model_calls=8000,scoring_records=10)
        spec['required_terminal_result']='FIXED_RISK_AND_NUMERICAL_QUALITY_COMPLETE_NOT_RUNTIME_ADMISSION'
        spec['remaining_implementation_launch_blockers']=['No activation or runtime validation has been performed.']
        spec['fixed_risk_runtime_verified']=False
        io=copy.deepcopy(old['io_manifest_template'])
        io.update(execution_enabled=False,training_authorized=False,execution_ready=False,
            output_root=None,writer_pid=None,protocol_sha256=None,path_rule_count=len(declared),policy_runtime_tested=False)
        # Keep original scientific inputs. Add exact immutable reference inputs
        # only for the JSON consumer; no blanket reference read tree is granted.
        files={os.path.normcase(str(Path(r['path']).resolve())):r for r in io['read_only_files']}
        def allow(binding,roles):
            row=copy.deepcopy(binding);key=os.path.normcase(str(Path(row['path']).resolve()))
            row['readers']=sorted(set(row.get('readers',[]))|set(roles))
            if key in files:
                assert files[key]['sha256']==row['sha256']
                row['readers']=sorted(set(row['readers'])|set(files[key].get('readers',[])))
            files[key]=row
        allow(protocol['reference_handoff_binding'],['worker','decision_consumer'])
        old_manifest=bind(OLD_ROOT/'quality_consumer_manifest.json')
        allow(old_manifest,['decision_consumer'])
        status=read(OLD_ROOT/'quality_decision/consumer_status.json')
        for row in status['input_bindings']:allow(row,['decision_consumer'])
        # Reference payloads can only be reached after the generation barrier.
        gated=set(io['generation_gated_files'])
        for row in files.values():
            if Path(row['path']).resolve().is_relative_to(OLD_ROOT):gated.add(row['path'])
        io['read_only_files']=list(files.values());io['generation_gated_files']=sorted(gated)
        plan=copy.deepcopy(protocol)
        projection=copy.deepcopy(old['proposed_limits']['original_backend_budget_projection'])
        projection['total_seconds']=5580
        plan.update(schema='c010_C7_source_chain_blueprint_v1',status='FULL_SOURCE_CHAIN_DISABLED_UNVALIDATED',
            owner_implemented=True,owned_C7_generation_and_risk_implemented=True,owned_JSON_consumer_implemented=True,
            owner_source_implemented=True,generation_risk_source_implemented=True,file_consumer_source_implemented=True,
            actual_watchdog_or_IO_validated=False,actual_C7_state_or_graph_validated=False,
            execution_enabled=False,training_authorized=False,evaluation_authorized=False,execution_ready=False,
            stage_bridge_enabled=False,runtime_literal_switch=False,permit=None,activation_id=None,output_root=None,
            backend_spec=spec,io_manifest_template=io,entry_source=bind(ROOT/'assets/c010_c7_runtime_v1.py'),
            backend_source=bind(ROOT/'assets/c010_c7_execution_backend_v1.py'),
            reference_manifest_binding=old_manifest,
            proposed_limits={'original_backend_budget_projection':projection},
            queue=[],automatic_retry=False,automatic_resume=False)
        # All preserved helper source bindings plus new sources. These are text
        # files only; parent/data/checkpoint payloads are not rehashed now.
        source_files={str(Path(r['path']).resolve()):r for r in old['runtime_source_bindings']}
        for p in source_paths+[ROOT/'assets/c010_c7_training_backend_v1.py',
                             ROOT/'utils/c010_auxiliary_group_c7_v1.py']:
            source_files[str(p.resolve())]=bind(p)
        plan['runtime_source_bindings']=list(source_files.values())
        for b in plan['runtime_source_bindings']:
            assert Path(b['path']).suffix=='.py' and bind(Path(b['path']))==b
        assert C.ARMS==('A_nine','B_four') and C.TRACKS==J.REFERENCE_TRACKS
        assert Q.PAIRINGS==(('A_vs_E9','E9','A_nine'),('B_vs_E9','E9','B_four'),('B_vs_A','A_nine','B_four'))
        assert not any(n in sys.modules for n in ('torch','numpy','models','trainers'))
        assert all(bind(Path(r['path']))==r for r in inputs)
        save('source_chain_blueprint_v1.json',plan)
        save('source_review_v1.json',dict(status='SOURCE_CHAIN_COMPILES_NOT_RUNTIME_VERIFIED',
            adapter_adaptations=adapter_audits,control_adaptations=control_audits,
            allowed_output_declarations=len(declared),synthetic_rule_inventory_writer_PID=123456,
            new_C7_checkpoint_slots=5,new_C7_capture_slots=10,new_C7_metric_slots=10,
            numerical_method_calls=0,backend_instances=0,owners_or_children_launched=0,
            IO_hooks_installed=0,model_calls=0,VJP=0,updates=0,new_generation=0,
            new_motion_measurements=0,new_quality_evaluator_calls=0,
            capture_bundle_or_checkpoint_payloads_read=0,
            reference_packet_bindings_reused_not_rehashed=True,original_modules_and_registries_unchanged=True))
        save('completion_v1.json',dict(status='COMPLETE_DISABLED_C7_SOURCE_CHAIN_NOT_ADMITTED',
            input_bindings=inputs,inputs_unchanged=True,preparation_script=bind(Path(__file__)),
            output_bindings=[bind(OUT/n) for n in ('scope_v1.json','source_chain_blueprint_v1.json','source_review_v1.json')],
            runtime_source_bindings=plan['runtime_source_bindings'],training_authorized=False,queue=[]))
        print(json.dumps(dict(status='SOURCE_CHAIN_COMPILES_NOT_RUNTIME_VERIFIED',
            adapter_nodes=len(adapter_audits),control_nodes=len(control_audits),
            output_rules=len(declared),owners_or_children_launched=0,model_calls=0,updates=0,
            new_scores=0,execution_ready=False)))
    except Exception as exc:
        save('failure_v1.json',dict(status='SOURCE_PREPARATION_STOP',error_type=type(exc).__name__,error=str(exc)))
        raise


if __name__=='__main__':
    main()
