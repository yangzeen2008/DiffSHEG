"""Source/metadata-only preparation. Never import or invoke the runtime actors."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_owned_runtime_CPU_20261102_v2'
MIB=1<<20


def read(path):
    path=Path(path)
    assert path.suffix=='.json' and path.stat().st_size<=MIB,'Metadata only'
    return json.loads(path.read_text('utf-8'))


def binding(path):
    path=Path(path).resolve()
    assert path.suffix.lower() in ('.py','.json','.jsonl','.md','.txt') or path.name=='STOP_REQUESTED','Source and metadata only'
    assert 'sealed' not in str(path).lower(),'No sealed outputs'
    return dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(row):
    assert binding(row['path'])=={k:row[k] for k in ('path','bytes','sha256')},row['path']


def save(name,value):
    raw=json.dumps(value,indent=2,allow_nan=False).encode()
    assert len(raw)<=MIB
    with (OUT/name).open('xb') as stream:stream.write(raw)


def function(tree,name):
    return next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)


def dump(value):
    return ast.dump(value,include_attributes=False)


def call_named(tree,name):
    return next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and ast.unparse(n.func)==name)


def main():
    assert not OUT.exists(),'Exclusive metadata preparation; no automatic retry'
    previous_root=ROOT/'logs/c010_owned_training_io_CPU_20261102'
    previous=read(previous_root/'final_handoff_v1.json')
    assert previous['status']=='OWNED_TRAINING_IO_POLICY_STATIC_ONLY_NOT_INSTALLED_OR_INTEGRATED'
    frozen=previous['immutable_bindings_verified']+previous['artifacts']+previous['sources']+[previous['record'],
        binding(previous_root/'final_handoff_v1.json')]+previous['initial_metadata_assertion_failure_preserved']
    frozen=list({v['path']:v for v in frozen}.values())
    failure_root=ROOT/'logs/c010_owned_runtime_preparation_failure_CPU_20261102'
    frozen += [binding(failure_root/'failed_prepare_source_v1.py'),binding(failure_root/'failure_v1.json')]
    first_static=ROOT/'logs/c010_owned_runtime_CPU_20261102'
    frozen += [binding(p) for p in first_static.iterdir() if p.is_file()]
    for row in frozen:checked(row)
    spec=read(previous_root/'disabled_training_IO_wiring_spec_v1.json')
    io=read(previous_root/'disabled_training_IO_manifest_v1.json')
    protocol_path=ROOT/'logs/c010_auxiliary_bundle_runtime_protocol_CPU_20261102/disabled_single_attempt_protocol_v1.json'
    protocol=read(protocol_path)
    sources=[ROOT/'assets/c010_owned_runtime_control_v1.py',ROOT/'assets/c010_owned_backend_v1.py',Path(__file__)]
    trees=[ast.parse(p.read_text('utf-8')) for p in sources]
    for path,tree in zip(sources,trees):compile(tree,str(path),'exec')  # No exec, import or bytecode file.
    control,backend,_=trees
    for tree in trees:
        for node in tree.body:
            if isinstance(node,(ast.Import,ast.ImportFrom)):
                names=[v.name for v in node.names] if isinstance(node,ast.Import) else [node.module]
                assert not any(v.split('.')[0] in ('torch','numpy','models','trainers','datasets') for v in names)
    switch=next(n for n in control.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='LIVE_OWNED_RUNTIME_ENABLED' for t in n.targets))
    assert isinstance(switch.value,ast.Constant) and switch.value.value is False
    assert ast.unparse(function(control,'owner_main').body[0])=='closed_gate(plan, permit)'
    assert 'LIVE_OWNED_RUNTIME_ENABLED' in ast.unparse(function(control,'child_main').body[0])
    assert 'LIVE_OWNED_RUNTIME_ENABLED' in ast.unparse(function(control,'closed_gate').body[0])
    run=function(backend,'run_owned')
    assert ast.unparse(run.body[0])=='self.context.authorize()'
    first_import=min(n.lineno for n in ast.walk(run) if isinstance(n,ast.Import)
        and any(v.name in ('torch','numpy') for v in n.names))
    early=next(n.lineno for n in ast.walk(run) if isinstance(n,ast.Call)
        and 'Early IO must already be installed' in ast.unparse(n))
    assert early<first_import
    child=function(control,'child_main')
    assert ast.unparse(child).index('context.install_io()')<ast.unparse(child).index('from assets.c010_owned_backend_v1')
    methods={n.name for n in next(n for n in backend.body if isinstance(n,ast.ClassDef)).body
             if isinstance(n,ast.FunctionDef)}
    inherited=['_train_arm','_restore_parent','_options','_install_archive','_seed','_rng','_restore_rng']
    assert not set(inherited)&methods
    original_path=ROOT/'utils/c010_auxiliary_bundle_real_backend_v1.py'
    original=ast.parse(original_path.read_text('utf-8'))
    clean=function(backend,'_clean_checkpoint');old_clean=function(original,'_clean_checkpoint')
    assert dump(call_named(clean,'t.save'))==dump(call_named(old_clean,'t.save'))
    assert dump(call_named(clean,'self.torch.save'))==dump(call_named(old_clean,'self.torch.save'))
    old_order=next(n for n in ast.walk(function(original,'run')) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='orders' for t in n.targets))
    new_order=next(n for n in ast.walk(run) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='orders' for t in n.targets))
    assert dump(old_order)==dump(new_order)
    risk_path=ROOT/'assets/c010_auxiliary_bundle_fixed_risk_v1.py'
    risk_tree=ast.parse(risk_path.read_text('utf-8'))
    old_risk=function(risk_tree,'run');bridged=copy.deepcopy(old_risk)
    assert 'FIXED_RISK_DISABLED_WITH_FULL_RUN' in ast.unparse(old_risk.body[0])
    bridged.body[0]=ast.parse('owned_risk_guard(self)').body[0]
    assert [dump(v) for v in bridged.body[1:]]==[dump(v) for v in old_risk.body[1:]]
    compile(ast.fix_missing_locations(ast.Module(body=[bridged],type_ignores=[])),'owned_risk_static_only','exec')
    assert not spec['training_authorized'] and not io['execution_enabled'] and not protocol['execution_enabled']
    assert spec['output'] is None and spec['owner_budget'] is None
    assert io['output_root'] is io['writer_pid'] is io['protocol_sha256'] is None
    runtime_sources=sources[:2]+[ROOT/'assets/c010_owned_training_io_v1.py',ROOT/'assets/c010_owned_dependency_io_v1.py',
        original_path,ROOT/'utils/c010_auxiliary_bundle_prepare_v1.py',risk_path,
        ROOT/'assets/c010_auxiliary_bundle_quality_backend_v1.py',ROOT/'assets/c010_auxiliary_bundle_risk_quality_backend_v1.py',
        Path(spec['metric_producer']['path']),Path(spec['quality_consumer']['path']),Path(spec['quality_evaluator']['path'])]
    runtime_sources=list(dict.fromkeys(runtime_sources))
    plan=dict(schema='c010_owned_runtime_disabled_plan_v1',status='STATIC_WIRING_ONLY_NOT_RUNTIME_VALIDATED',
        execution_enabled=False,training_authorized=False,execution_ready=False,stage_bridge_enabled=False,
        runtime_literal_switch=False,owner_budget=None,output=None,output_root=None,permit=None,attempt_nonce=None,launcher=None,
        execution_command_created=False,queue=[],automatic_retry=False,automatic_resume=False,automatic_extension=False,
        entry_source=binding(sources[0]),backend_source=binding(sources[1]),risk_source=binding(risk_path),
        runtime_source_bindings=[binding(p) for p in runtime_sources],backend_spec=spec,io_manifest_template=io,
        original_disabled_protocol_binding=binding(protocol_path),proposed_limits=protocol['proposed_limits'],
        proposed_counts=protocol['proposed_counts'],counts_are_proposals_not_actual_activity=True,
        risk_bridge='Only first admission statement replaced under separate closed owner gate; original numeric AST preserved',
        new_endpoint_epoch_metadata='Owned checkpoint receipt adds epoch for the pre-existing fixed-risk endpoint identity requirement',
        native_write_and_multiprocess_quota_limits='Cooperative writer and independent sampled inventory; no OS sandbox, hard partition or atomic cross-process reservation',
        remaining_runtime_unknowns=['fresh process/launcher identity and ancestry','early IO with real dependency imports',
            'bounded stdout overflow and stalls','correct PID cleanup and STOP terminal publication',
            'checkpoint serialization replay and budget fit','real gradient connection','metric/decision subprocess chain',
            'full numerical parity and actual quality/risk'])
    actual=dict(owner_calls=0,research_worker_launches=0,CPU_child_launches=0,IO_install_calls=0,
        model_calls=0,backward_or_VJP=0,optimizer_updates=0,sampling_calls=0,physical_scores=0,
        quality_or_risk_evaluations=0,research_payload_reads=0,research_payload_writes=0,
        new_synthetic_tests=0,old_tests_repeated=0)
    OUT.mkdir()
    save('disabled_owned_runtime_plan_v1.json',plan)
    save('static_readback_v1.json',dict(status='SOURCE_AST_AND_METADATA_REVIEW_ONLY',compiled_sources=3,
        no_runtime_actor_imported=True,early_IO_before_numerical_imports_source_order=True,
        all_public_entries_default_closed=True,inherited_original_methods=inherited,
        checkpoint_serializer_and_RNG_payload_AST_preserved=True,paired_epoch_order_AST_preserved=True,
        risk_numeric_body_AST_preserved_after_single_admission_replacement=True,
        real_endpoint_epoch_field_explicitly_added=True,bounded_pipe_source_present=True,
        cleanup_identity_and_original_deadline_source_present=True,runtime_behavior_validated=False,
        static_compile_not_process_or_IO_acceptance=True,actual=actual,sources=[binding(p) for p in sources],
        immutable_bindings_verified=frozen,plan_binding=binding(OUT/'disabled_owned_runtime_plan_v1.json')))
    for row in frozen:checked(row)
    assert not any(k.split('.')[0] in ('torch','numpy','models','trainers','datasets') for k in sys.modules)
    print('OWNED_RUNTIME_SOURCE_STATIC_ONLY: three compiled sources; actors not imported or launched')


if __name__=='__main__':main()
