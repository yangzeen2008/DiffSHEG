"""Source/metadata-only admission reconciliation, not another model probe.

No neural imports, weights/array reads, tests, GPU query, launcher or permit.
Keep the existing scientific design; identify only necessary new execution seams.
"""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/c010_antithetic_full_pair_admission_CPU_20261107_v2'


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def binding(path):
    p = Path(path).resolve(); raw = p.read_bytes()
    return dict(path=str(p), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def declaration(relative, name):
    p = ROOT/relative; tree = ast.parse(p.read_text(encoding='utf-8'))
    parts = name.split('.')
    node = next(n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == parts[0])
    if len(parts) == 2:
        node = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == parts[1])
    return dict(source=binding(p), declaration=name, line=node.lineno, end_line=node.end_lineno), node


def main():
    OUT.mkdir(exist_ok=False)
    def save(name, value):
        with (OUT/name).open('x', encoding='utf-8') as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        return binding(OUT/name)
    design_path = ROOT/'logs/c010_antithetic_equal_compute_design_CPU_20261107_v1/design_v1.json'
    evidence_path = ROOT/'logs/c010_antithetic_minimum_update_acceptance_readback_CPU_20261107_v1/acceptance_readback_v1.json'
    definition_path = ROOT/'logs/c010_antithetic_minimum_update_bridge_CPU_20261107_v1/definition_v1_prepared.json'
    design, evidence, definition = read(design_path), read(evidence_path), read(definition_path)
    assert evidence['status'] == 'PASS_EXACT_8_ROOTS_8_VJPS_2_ORIGINAL_ADAM_UPDATES'
    assert design['counts']['updates_per_arm'] == 755 and design['counts']['total_training_updates'] == 1510
    original_sources = []
    for relative, sha in definition['source_bindings'].items():
        b = binding(ROOT/relative); assert b['sha256'] == sha; original_sources.append(b)
    declarations = [
        ('utils/c010_antithetic_learning_cpu_v1.py', 'BatchPlan'),
        ('utils/c010_antithetic_learning_cpu_v1.py', 'PairSchedule'),
        ('assets/c010_antithetic_learning_backend_v1.py', 'TorchPairedRuntime._gradient_branch'),
        ('assets/c010_antithetic_learning_backend_v1.py', 'TorchPairedRuntime.paired_microbatch'),
        ('assets/c010_antithetic_learning_backend_v1.py', 'TorchPairedRuntime.optimizer_boundary'),
        ('assets/c010_antithetic_learning_backend_v1.py', 'TorchPairedRuntime.checkpoint'),
        ('assets/c010_antithetic_learning_backend_v1.py', 'DisabledLearningBackend._train_restored_arm'),
        ('assets/c010_antithetic_pair_real_ports_v1.py', 'train_stage_body'),
        ('assets/c010_antithetic_pair_real_ports_v1.py', 'evaluation_stage_body'),
        ('assets/c010_antithetic_pair_real_ports_v1.py', 'current_risk_type'),
        ('assets/c010_antithetic_pair_flow_v1.py', 'GenerationBarrier'),
        ('assets/c010_antithetic_pair_flow_v1.py', 'PairCoordinator._body'),
        ('assets/c010_antithetic_pair_supervision_v1.py', 'StageSupervisor._watch_body'),
        ('assets/c010_saved_endpoint_evaluation_backend_v1.py', 'EvaluationBackend.run_evaluation'),
        ('assets/c010_saved_endpoint_evaluation_runtime_v1.py', 'Context.authorize'),
        ('assets/c010_saved_endpoint_evaluation_runtime_v1.py', 'Context.enter_phase'),
        ('assets/c010_saved_endpoint_evaluation_runtime_v1.py', 'Context.spawn_role'),
        ('assets/c010_saved_endpoint_evaluation_runtime_v1.py', 'Context.check'),
        ('assets/c010_owned_training_io_v1.py', 'OwnedTrainingIO.inventory'),
        ('assets/c010_antithetic_minimum_update_services_v1.py', 'MinimumUpdateAPIs'),
    ]
    facts, nodes = {}, {}
    for relative, name in declarations:
        fact, node = declaration(relative, name); facts[name] = fact; nodes[name] = node
    full_loop = ast.unparse(nodes['DisabledLearningBackend._train_restored_arm'])
    old_port = ast.unparse(nodes['train_stage_body'])
    checkpoint = ast.unparse(nodes['TorchPairedRuntime.checkpoint'])
    def has_expression(node, text):
        target = ast.dump(ast.parse(text, mode='eval').body)
        return any(ast.dump(n) == target for n in ast.walk(node))
    loop = nodes['DisabledLearningBackend._train_restored_arm']
    assert any(isinstance(n, ast.For) and has_expression(n.iter, 'zip(plan.epochs, orders)')
               and isinstance(n.target, ast.Tuple) and [v.id for v in n.target.elts] == ['epoch','order']
               for n in ast.walk(loop))
    assert has_expression(loop, 'counter.clean_epoch(epoch)')
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'checkpoint'
               for n in ast.walk(loop))
    assert has_expression(loop, "budget.stage_start('TRAIN_'+arm, budget.limits.arm_seconds)")
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == '_open_body'
               and has_expression(n.func.value, 'ColdArmFactory()') for n in ast.walk(nodes['train_stage_body']))
    assert any(isinstance(n, ast.keyword) and n.arg == 'PCG64_states' for n in ast.walk(nodes['TorchPairedRuntime.checkpoint']))
    assert any(isinstance(n, ast.keyword) and n.arg == 'automatic_resume' and isinstance(n.value, ast.Constant)
               and n.value.value is False for n in ast.walk(nodes['TorchPairedRuntime.checkpoint']))
    runtime_tree = ast.parse((ROOT/'assets/c010_saved_endpoint_evaluation_runtime_v1.py').read_text(encoding='utf-8'))
    phases = ast.literal_eval(next(n.value for n in runtime_tree.body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'PHASES' for t in n.targets)))
    internal_phase_sum = sum(seconds for _, seconds in phases)
    assert internal_phase_sum == 4380
    assert has_expression(nodes['Context.enter_phase'], "self.grant['worker_active_deadline']")
    assert has_expression(nodes['OwnedTrainingIO.inventory'], "groups['total'] <= 24*GIB")
    assert has_expression(nodes['OwnedTrainingIO.inventory'], "groups['non_checkpoint'] <= 2*GIB")
    assert has_expression(nodes['OwnedTrainingIO.inventory'], 'shutil.disk_usage(self.root).free >= 16*GIB')
    matrix = [
        dict(id='MATH_AND_STREAMS', status='REUSE_WITHOUT_NEW_MATH_OR_RESEARCH',
             reuse=['BatchPlan', 'PairSchedule', 'TorchPairedRuntime._gradient_branch',
                    'TorchPairedRuntime.paired_microbatch', 'TorchPairedRuntime.optimizer_boundary'],
             evidence='Existing CPU schedule/weight/state work plus actual minimum training 8/8/2; no repeat.',
             missing='No new numerical mechanism here.'),
        dict(id='COLD_SOURCE_READ', status='REUSE_ACCEPTED_V4_FACTORY_NOT_OLD_PORT_ALIAS',
             reuse=['assets/c010_antithetic_probe_source_v4.py'],
             evidence='Raw source newline preservation and original restoration passed actual v5 and minimum training.',
             missing='train_stage_body still names old ColdArmFactory; new private port must bind the accepted factory.'),
        dict(id='FULL_LOOP_AND_EPOCHS', status='LOOP_EXISTS_NEW_SCOPE_BINDING_NEEDED',
             reuse=['DisabledLearningBackend._train_restored_arm', 'TorchPairedRuntime.checkpoint'],
             evidence='Five-epoch loop, original tail weighting and clean_epoch checkpoints already declared; minimum update did not exercise epochs.',
             missing='Full-profile API actions around existing pair/update/checkpoint calls; bind role absolute deadline so internal stage_start cannot extend restoration budget.'),
        dict(id='FULL_TRAIN_ROLE_AND_IO', status='NEW_NECESSARY_INTERFACE',
             reuse=['BoundIdentity', 'Counters', 'OwnedOutput', 'original process controls'],
             evidence='Do not relax MinimumUpdateLease/APIs/IO: those intentionally allow only four VJPs, one step and one exact snapshot.',
             missing='Separate exact 3010 VJP /755 step /5 epoch-save scope per arm and exact e010-e014 output paths; 32GiB family quota, no resume or promotion.'),
        dict(id='PAIR_COORDINATION', status='REUSE_FLOW_RULES_NEW_OWNER_TRANSPORT',
             reuse=['PairCoordinator._body', 'StageSupervisor._watch_body'],
             evidence='Existing stages already TRAIN_I/TRAIN_AT/EVALUATE; independent parent anchors, fixed e014 and exited identities are required.',
             missing='New full-scope grants/current owner and endpoint registry; cap stage watch by the issued role absolute deadline, never reuse minimum-update claim.'),
        dict(id='GENERATION_AND_QUALITY', status='REUSE_NUMERICAL_AND_BARRIER_BODIES',
             reuse=['GenerationBarrier', 'evaluation_stage_body', 'current_risk_type', 'EvaluationBackend.run_evaluation'],
             evidence='Current aliases E9/I/AT, all30-before-labels, original risk and full 2890 cost rules already exist.',
             missing='Bind new actual e014 endpoint hashes and current family, not prior A/B outputs or old evaluation permits.'),
        dict(id='CURRENT_EVALUATION_CONTEXT', status='NEW_NECESSARY_INTERFACE',
             reuse=['Existing Context phase/CPU-role/IO primitives through new owned adapter'],
             evidence='Existing services have no new_evaluation_context implementation. Legacy Context expects distinct protocol/permit/attestation fields.',
             missing='New evaluation and scorer role projection, declared read-only endpoints, exact IO manifest, generation unlock, current CPU child entry and parent telemetry during CPU scoring.'),
        dict(id='NESTED_TIME_AND_OUTPUT', status='KEEP_STRICTER_SUBLIMITS_WITHOUT_EXPANSION',
             reuse=['Context.enter_phase', 'OwnedTrainingIO.inventory'],
             evidence='Legacy evaluation phase maxima sum4380 but global evaluation allocation is4200; local deadlines clamp to worker_active_deadline.',
             missing='Pin evaluation active deadline to min(eval_start+4200, owner_total-cleanup); evaluation IO root must exclude training snapshots and retain noncheckpoint2GiB/cache512MiB sublimits.'),
    ]
    save('reuse_and_gap_matrix_v1.json', dict(status='SOURCE_AND_METADATA_RECONCILIATION_ONLY',
         matrix=matrix, source_declarations=facts, source_facts=dict(
             existing_loop_resets_local_stage_deadline=True, must_pin_to_new_absolute_role_deadline=True,
             old_train_port_names_old_factory=True, accepted_factory_is_separate=True,
             legacy_evaluation_phase_sum=internal_phase_sum, global_evaluation_cap=4200,
             internal_phase_caps_are_not_added_authorization=True),
         additional_model_calls=0, additional_updates=0, tests_rerun=0))
    GIB = 1 << 30
    observed_size = max(row['snapshot']['bytes'] for row in evidence['per_arm'])
    original_size = evidence['original_parent_disk_rehashed_unchanged']['bytes']
    scenario_file = max(observed_size, original_size)
    snapshots = scenario_file * 10
    quota = 32*GIB; per_file = 3*GIB
    import psutil
    available = dict(host_available_bytes=psutil.virtual_memory().available,
                     disk_free_bytes=shutil.disk_usage(ROOT).free, GPU_queried=False,
                     snapshot_only_not_a_reservation=True)
    resources = dict(status='FIXED_PROTECTION_PROPOSAL_NOT_A_CERTIFIED_UPPER_BOUND',
        actual_minimum_training=evidence['resource_observations'],
        proposed_caps=dict(host_rss_bytes=16*GIB, cuda_allocated_bytes=10*GIB,
                           cuda_reserved_bytes=11*GIB, output_bytes=quota, checkpoint_bytes=per_file),
        checkpoint_scenario=dict(reference_file_bytes=scenario_file, ten_epoch_files_bytes=snapshots,
             plus_one_maximum_partial_bytes=snapshots+per_file,
             remaining_family_bytes_in_this_scenario=quota-snapshots-per_file,
             all_ten_at_per_file_caps_plus_partial_bytes=11*per_file,
             cap_sums_fit_family_quota=11*per_file <= quota,
             caveat='Observed-size projection is not a maximum. All file caps cannot coexist; shared quota must STOP rather than grow.'),
        evaluation_subroot_caps=dict(total_bytes=24*GIB, noncheckpoint_bytes=2*GIB,
             cache_bytes=512*(1<<20), logs_bytes=64*(1<<20),
             fixed_risk_bytes=32*(1<<20), quality_decision_bytes=32*(1<<20),
             ongoing_disk_free_floor_bytes=16*GIB),
        candidate_initial_disk_floor_bytes=quota+16*GIB,
        disk_floor_reason='Stricter availability gate: proposed32GiB family writes plus inherited16GiB free floor; not permission to write48GiB.',
        existing_host_initial_floor_bytes=16*GIB, existing_GPU_initial_floor_bytes=10*GIB,
        available_metadata=available, certified_upper_bound=False,
        throughput='64.843s includes cold restore/state hashes/disk IO and cannot be multiplied by755. Retain hard deadlines; no extra throughput probe.')
    save('resource_reconciliation_v1.json', resources)
    draft = dict(schema='c010_antithetic_full_pair_contract_draft_v1',
        status='RECONCILED_DESIGN_FOR_NECESSARY_WIRING_NOT_EXECUTABLE',execution_enabled=False,
        training_authorized=False,evaluation_authorized=False,formal_start_authorized=False,
        user_instruction=None,activation_created=False,
        scientific_design_binding=binding(design_path),actual_minimum_training_binding=binding(evidence_path),
        expected_train_per_arm=dict(logical_microbatches=1505,root_calls=3010,VJPs=3010,updates=755,
            original_Adam_step=1510,terminal_Adam_step=2265,epochs=[10,11,12,13,14],epoch_checkpoints=5),
        expected_evaluation=dict(generation_root_calls=24000,risk_root_calls=768,
            generation_receipts=30,scoring_inputs=30,optimizer_constructions=0,updates=0,VJPs=0),
        expected_totals=dict(root_calls=30788,training_root_calls=6020,VJPs=6020,updates=1510),
        preserve=dict(parent='Original E9/Adam1510',objective='Original complete nine with original detach',
            precision='FP32',learning_rate=2e-5,clip=0.5,microbatch=128,accumulation=2,
            drop_last=False,commit_first_branch_BN_RNG=True,epochs=[10,11,12,13,14],
            no_smoothing_or_inference_changes=True,no_new_score_or_tolerance=True,
            core_quality_fields=5,all_cost_rows_per_comparison=2890),
        phases=['TRAIN_I','TRAIN_AT','EVALUATE'],independent_parent_workers=True,
        only_fixed_e014_endpoints=True,no_endpoint_chaining=True,all30_before_any_labels=True,
        limits=dict(total_seconds=10800,setup_seconds=900,arm_seconds=2700,evaluation_seconds=4200,
            cleanup_seconds=300,**resources['proposed_caps']),
        absolute_deadlines='Every phase and child deadline is clamped to original owner deadline and issued role deadline; backend stage_start never grants extra restoration time.',
        evaluation_phase_caps=list(phases),evaluation_phase_sum_is_not_global_authorization=True,
        evaluation_IO_subroot_isolated_from_training=True,resource_contract=binding(OUT/'resource_reconciliation_v1.json'),
        output_root_proposed=str(ROOT/'logs/c010_antithetic_full_pair_real_20261107_once_v1'),
        candidate_initial_disk_floor_bytes=48*GIB,
        stopping='No automatic retry, resume, budget expansion, gate relaxation or default promotion. Preserve completed updates and possible_partial_step/null uncertainty.',
        blockers=['Full-training lease/API/epoch-file services and scoped runtime adapter',
            'New evaluation context/manifest/unlock/scorer-child bridge with shared time and telemetry',
            'Full owner/start and source/endpoint/closure/quality completion bindings',
            'Necessary focused validation and explicit formal-start authorization'],
        next_implementation='First add independent full-training quota/services and a runtime action wrapper around existing loop, accepted cold factory and checkpoint code; do not rewrite learning math or rerun old batch/BN research.',
        no_new_probe_or_shorter_quality_trial=True,no_full_run_started=True,
        automatic_retry=False,automatic_resume=False,queue=[])
    assert sum((900,2700,2700,4200,300)) == draft['limits']['total_seconds']
    assert draft['expected_totals']['root_calls'] == 6020+24000+768
    assert not Path(draft['output_root_proposed']).exists() and 'torch' not in sys.modules
    save('draft_contract_v1.json', draft)
    save('preserved_bindings_v1.json', dict(status='EXACT_HASH_MATCH',bindings=original_sources+
         [binding(design_path),binding(evidence_path),binding(definition_path)]))
    print(json.dumps(dict(status=draft['status'],components_reviewed=len(matrix),
         original_sources_verified=len(original_sources),new_model_calls=0,new_updates=0,
         disk_available_bytes=available['disk_free_bytes'],candidate_disk_floor_bytes=48*GIB,
         legacy_phase_sum=4380,global_evaluation_cap=4200,all_checkpoint_caps_fit_family=False),ensure_ascii=False))


if __name__ == '__main__': main()
