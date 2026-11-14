"""Prepare disabled training-output IO metadata without installing or writing payloads."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_owned_training_io_CPU_20261102'
sys.path.insert(0,str(ROOT))
from assets.c010_owned_training_io_v1 import output_rules, MIB, GIB


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def binding(path):
    path=Path(path).resolve()
    if path.suffix.lower() in ('.tar','.npz','.npy','.rng','.mdb','.bvh','.pt','.pth','.zip'):
        raise RuntimeError('Preparation reads code/metadata only')
    return dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(value):
    assert binding(value['path'])=={k:value[k] for k in ('path','bytes','sha256')},value['path']
    return value


def save(path,value):
    raw=json.dumps(value,indent=2,allow_nan=False).encode('utf-8')
    assert len(raw)<=MIB
    with Path(path).open('xb') as stream:
        stream.write(raw)


def main():
    assert not OUT.exists(),'Exclusive IO metadata preparation'
    prior_root=ROOT/'logs/c010_auxiliary_bundle_fixed_risk_CPU_20261102'
    prior=read(prior_root/'final_handoff_v1.json')
    assert prior['status']=='NEW_ENDPOINT_FIXED_RISK_ADAPTER_STATIC_WIRING_ONLY_NOT_MEASURED'
    frozen=prior['immutable_bindings_verified']+prior['artifacts']+prior['sources']
    frozen += [prior['original_helper_source'],prior['record'],binding(prior_root/'final_handoff_v1.json')]
    frozen=list({row['path']:row for row in frozen}.values())
    for row in frozen:
        checked(row)
    spec=read(prior_root/'disabled_risk_quality_wiring_spec_v1.json')
    risk=read(prior_root/'disabled_fixed_risk_definition_v1.json')
    protocol=read(ROOT/'logs/c010_auxiliary_bundle_runtime_protocol_CPU_20261102/disabled_single_attempt_protocol_v1.json')
    source_protocol=read(spec['original_protocol']['path'])
    source_names=sorted(name for name in source_protocol['source_hashes'] if name.endswith('.py')
                        and name.startswith(('models/','trainers/','datasets/','utils/','options/')))
    assert len(source_names)==53
    rules=output_rules(source_names,1)  # Schema enumeration only, never a live writer/permit.
    assert len(rules)==412
    assert sum(row['kind']=='checkpoint' for row in rules.values())==10
    assert sum(row['kind']=='checkpoint_stage' for row in rules.values())==20
    assert sum(row['kind']=='rng' for row in rules.values())==10
    assert sum(row['kind']=='capture' for row in rules.values())==30
    assert sum(row['kind']=='score_input' for row in rules.values())==30
    assert sum(row['cap'] for row in rules.values() if row['kind']=='log')==64*MIB
    v4=read(ROOT/'logs/c010_auxiliary_bundle_zero_acceptance_prepare_CPU_20261102_v4/plan_v1.json')
    declared_inputs=[spec['parent'],spec['generation_features'],spec['loss_labels'],spec['source_archive'],
                     risk['input_bindings']['training_bank']]+v4['statistics']
    read_files=[dict(row,readers=['owner','worker']) for row in declared_inputs]
    policy=dict(schema='c010_owned_training_IO_manifest_v1',execution_enabled=False,
        training_authorized=False,execution_ready=False,output_root=None,writer_pid=None,protocol_sha256=None,
        archived_source_names=source_names,read_only_files=read_files,
        read_only_trees=[str(Path(spec['cache_root'])/'train')],
        generation_gated_files=[spec['loss_labels']['path'],risk['input_bindings']['training_bank']['path']],
        payload_bindings_are_reused_declarations_not_reread=True,
        path_rule_count=412,rule_inventory_writer_PID_is_placeholder_only=1,
        roles=['owner','worker','physical_scorer','decision_consumer'],
        bootstrap_files=['owner_token_v1.json','runtime_spec_v1.json','worker_output_v1.txt'],
        required_installation='Fresh owner-created root, live ancestry/create-time/token/role binding; before Torch/NumPy and archived imports; -B required',
        child_attach_requires_owner_inventory_and_generation_manifest=True,
        all30_bound_generated_files_before_dev_GTs_and_risk_score_outputs=True,
        checkpoint_policy='Only exact worker-PID .partial.tmp -> .partial -> .tar; one transaction; no overwrite/delete/retry',
        generation_commit_array_authentication_or_OS_sandbox_claimed=False,
        actual_rule_inventory_includes_all53_archived_source_leaves=True,
        bytecode_read_probes_allowed_only_if_absent=True,
        quotas=dict(output_bytes=24*GIB,non_checkpoint_bytes=2*GIB,log_bytes=64*MIB,
            checkpoint_file_bytes=2*GIB,RNG_and_JSON_or_NPZ_file_bytes=MIB,
            cache_and_temporary_bytes=512*MIB,cache_file_bytes=16*MIB,
            risk_subtree_bytes=32*MIB,decision_subtree_bytes=32*MIB,
            maximum_files=4096,maximum_depth=16,disk_free_floor_bytes=16*GIB,inventory_seconds=2),
        quota_boundaries=dict(bounded_writer_checks_extent_before_each_write=True,
            native_serialization_reserves_one_slot_and_checks_before_and_after=True,
            Python_audit_does_not_intercept_native_byte_writes_or_inherited_FDs=True,
            reservations_process_local_not_cross_process_atomic=True,
            external_owner_independent_inventory_and_bounded_stdout_pump_required=True,
            no_hard_disk_partition_or_zero_overshoot_claim=True),
        no_existing_backend_writer_or_launcher_changed=True,policy_runtime_tested=False)
    sources=[ROOT/'assets/c010_owned_training_io_v1.py',Path(__file__)]
    for source in sources:
        compile(ast.parse(source.read_text('utf-8')),str(source),'exec')
    tree=ast.parse(sources[0].read_text('utf-8'))
    for node in tree.body:
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[value.name for value in node.names] if isinstance(node,ast.Import) else [node.module]
            assert not any(value.split('.')[0] in ('torch','numpy','models','trainers','datasets') for value in names)
    io_class=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='OwnedTrainingIO')
    methods={n.name:n for n in io_class.body if isinstance(n,ast.FunctionDef)}
    assert 'execution_enabled' in ast.unparse(methods['install'].body[0])
    assert 'super().install()' in ast.unparse(methods['install'])
    readonly_source=ROOT/'assets/c010_owned_dependency_io_v1.py'
    readonly_binding=binding(readonly_source)
    assert readonly_binding['sha256']=='1c0ce4237f2f3d62d71fec7a6b109a3eb6e13493835b000ba0899e44a3976714'
    dataset_source=ROOT/'logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v4/bound_sources/datasets/beat.py'
    assert binding(dataset_source)['sha256']==source_protocol['source_hashes']['datasets/beat.py']
    assert "readonly=True, lock=False" in dataset_source.read_text('utf-8')
    OUT.mkdir()
    save(OUT/'disabled_training_IO_manifest_v1.json',policy)
    save(OUT/'path_rule_inventory_PID_PLACEHOLDER_ONLY_v1.json',dict(origin='SCHEMA_ENUMERATION_ONLY_NO_IO',
        placeholder_PID=1,runtime_requires_actual_writer_PID_and_owned_root=True,rules=rules))
    wiring=copy.deepcopy(spec)
    wiring.update(schema='c010_auxiliary_bundle_training_IO_wiring_v1',
        training_IO_source=binding(sources[0]),training_IO_manifest=binding(OUT/'disabled_training_IO_manifest_v1.json'),
        training_IO_installation_or_backend_writers_connected=False,
        owner_budget=None,output=None,training_authorized=False,execution_enabled=False,execution_ready=False,
        remaining_implementation_launch_blockers=['OWNED_RUNTIME','TRAINING_IO_EARLY_INTEGRATION','COUNTS_PHASES_FILES'],
        automatic_retry=False)
    save(OUT/'disabled_training_IO_wiring_spec_v1.json',wiring)
    save(OUT/'static_readback_v1.json',dict(status='OWNED_TRAINING_IO_AND_QUOTAS_SOURCE_ONLY_NOT_INSTALLED',
        compiled_sources=2,exact_finite_file_rules=412,source_paths=53,
        checkpoint_final_paths=10,checkpoint_stage_paths=20,RNG_paths=10,
        capture_paths=30,score_input_paths=30,all_log_file_caps_sum_bytes=64*MIB,
        default_policy_disabled=True,old_readonly_IO_source_unchanged=readonly_binding,
        archived_LMDB_readonly_lock_false_source_reference=binding(dataset_source),
        native_and_multiprocess_quota_limits_explicit_not_hard_sandbox=True,
        actual=dict(policy_install_calls=0,audit_hook_installed=False,bounded_writer_calls=0,
            native_checkpoint_transactions=0,real_payload_writes=0,research_payload_reads=0,
            model_calls=0,backward_or_VJP=0,optimizer_updates=0,new_scores=0,new_synthetic_tests=0,old_tests_repeated=0),
        policy_runtime_verified=False,external_owner_or_early_worker_hook_implemented=False,
        training_authorized=False,queue_created=False,sources=[binding(p) for p in sources],
        immutable_bindings_verified=frozen,protocol_metadata_binding=binding(ROOT/'logs/c010_auxiliary_bundle_runtime_protocol_CPU_20261102/disabled_single_attempt_protocol_v1.json')))
    for row in frozen:
        checked(row)
    assert not any(k.split('.')[0] in ('torch','numpy','models','trainers','datasets') for k in sys.modules)
    print('OWNED_TRAINING_IO_STATIC_ONLY: exact paths/quotas specified; no hook or payload IO')


if __name__=='__main__':
    main()
