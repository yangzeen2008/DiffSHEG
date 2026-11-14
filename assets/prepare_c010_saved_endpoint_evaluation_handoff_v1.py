"""Publish immutable, metadata-only handoff for saved endpoints; no execution.

This is not an active backend spec, launcher, permit or resumption command.
"""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/c010_saved_endpoint_evaluation_handoff_CPU_20261106_v1'
PREP = ROOT/'logs/c010_auxiliary_pair_launch_20261106_single_v4'
RUN = ROOT/'logs/c010_auxiliary_pair_real_20261106_single_v4'


def load(path):
    return json.loads(Path(path).read_text('utf-8'))


def bind(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def save(name, value):
    with (OUT/name).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    assert not OUT.exists(), 'Preserve previous handoff; no automatic overwrite'
    closure = load(PREP/'activation_consumption_v1.json')
    active = load(PREP/'active_plan_v1.json')
    cpu = load(ROOT/'logs/c010_endpoint_publication_CPU_20261106_v1/owner_result_v1.json')
    assert closure['training_complete'] and closure['completed_updates_total'] == 1510
    assert closure['completed_updates_per_arm'] == dict(A_nine=755, B_four=755)
    assert closure['training_model_calls'] == 3010 and closure['generation_model_calls'] == 0
    assert closure['all_recorded_owned_identities_exited'] and not closure['partial_optimizer_step_possible']
    assert cpu['status'] == 'PASS_METADATA_ONLY_PUBLICATION' and cpu['error'] is None
    assert cpu['owned_exit_observation']['all_recorded_owned_identities_exited']
    events = [json.loads(row) for row in (RUN/'events.jsonl').read_text('utf-8').splitlines()]
    checkpoints = [r['checkpoint'] for r in events if r['event'] == 'clean_recovery_point']
    assert len(checkpoints) == 10 and not (RUN/'endpoints.json').exists()
    endpoints = closure['last_clean_endpoints']
    restores = []
    stat_checks = []
    for arm in ('A_nine', 'B_four'):
        selected = endpoints[arm]
        arm_points = [r for r in checkpoints if r['arm'] == arm]
        assert [r['epoch'] for r in arm_points] == list(range(10, 15))
        assert arm_points[-1] == selected and selected['additional_updates'] == 755
        for point in arm_points:
            p = Path(point['path'])
            assert p.resolve().is_relative_to(RUN.resolve()) and p.stat().st_size == point['bytes']
            assert Path(point['rng_path']).is_file()
            stat_checks.append(dict(path=str(p), bytes=p.stat().st_size, epoch=point['epoch'], arm=arm))
        restores.append(load(RUN/arm/'parent_restoration.json'))
    for key in ('model', 'parent_adam', 'trainable_layout', 'rng_after_restore'):
        assert restores[0][key] == restores[1][key], key
    disabled = load(ROOT/'logs/c010_lmdb_mapping_integration_CPU_20261106/disabled_owned_runtime_plan_v5.json')
    preserved = []
    for key in ('entry_source', 'backend_source'):
        original = disabled[key]
        assert bind(original['path']) == original
        preserved.append(original)
    new_source = ROOT/'assets/c010_owned_backend_v6.py'
    tree = ast.parse(new_source.read_text('utf-8'))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    assert [node.name for node in cls.body if isinstance(node, ast.FunctionDef)] == ['_save_json']
    sources = [bind(new_source), bind(ROOT/'assets/probe_c010_endpoint_publication_CPU_v1.py'), bind(Path(__file__))]
    spec = active['backend_spec']
    fixed_inputs = {key: spec[key] for key in (
        'original_protocol', 'original_config', 'source_archive', 'parent', 'generation_features',
        'loss_labels', 'source_registry', 'cache_manifests', 'metric_producer',
        'quality_consumer', 'quality_evaluator', 'fixed_risk_definition', 'fixed_risk_adapter')}
    stages = [dict(name=name, seconds=seconds) for name, seconds in (
        ('SETUP', 180), ('GENERATE_ALL30', 2400), ('FIXED_RISK_E9_A_B', 600),
        ('PREPARE_CPU_SCORE_INPUTS', 120), ('CPU_SCORE_ONLY', 900), ('FINAL_EVIDENCE_AUDIT', 180))]
    assert sum(row['seconds'] for row in stages) == 4380
    plan = dict(schema='c010_saved_endpoint_evaluation_handoff_v1',
        status='METADATA_HANDOFF_READY_EVALUATION_ONLY_RUNNER_NOT_IMPLEMENTED',
        execution_enabled=False, execution_ready=False, training_authorized=False,
        evaluation_authorized=False, launcher=None, permit=None, output_root=None, queue=[],
        automatic_retry=False, automatic_resume=False, automatic_training_extension=False,
        saved_endpoints_binding=None, fixed_input_bindings=fixed_inputs,
        cache_root=spec['cache_root'], quality_contract=spec['quality_contract'],
        proposed_actual_counts=dict(training_model_calls=0, backward_calls=0, optimizer_updates=0,
            optimizer_constructions=0, checkpoint_writes=0, generation_model_calls=24000,
            fixed_risk_model_calls=768, model_calls_total=24768, captures=30,
            fixed_risk_rows=11136, physical_cost_difference_rows=8670),
        historical_training_counts_kept_separate=dict(training_model_calls=3010, optimizer_updates=1510),
        proposed_limits=dict(owner_total_seconds=4800, owner_preflight_seconds=180,
            worker_active_seconds=4380, cleanup_seconds=120, owner_publication_seconds=120,
            stages=stages, resource_and_disk_limits_from_consumed_plan=active['proposed_limits'],
            limits_are_proposed_not_active=True),
        requirements=[
            'Fresh independent zero-update evaluation root; old stopped run remains read-only.',
            'No training phases, restore-parent calls, backward/VJP/step, optimizer construction or checkpoint writes.',
            'Do not call full run_owned or increment counters by historical training activity.',
            'Use a distinct evaluation admission gate and phase list, with training_authorized false.',
            'Resolve E9 and saved A/B endpoints from immutable bindings, not paths relative to new output root.',
            'Verify selected checkpoint bytes/hash/model identity before use; preserve fixed numerical sampling and loss bodies.',
            'Adapt fixed-risk pre/post actual counts from 27010/27778 to 24000/24768 explicitly, without changing loss math.',
            'Keep all30 generation label barrier, independent track histories, fixed risk grid and original joint-quality consumer.',
            'Keep every gain/regression and exposed-development-data limitations; do not promote defaults automatically.',
            'Stop on failure; never rerun the completed training arms to repair evaluation metadata.'],
        implementation_still_required=[
            'Evaluation-only controller and source bindings with independent phase/admission contract.',
            'Inference-only setup and existing numerical generation reuse without optimizer construction.',
            'Saved-endpoint fixed-risk adapter identity/count admission, unchanged numerical body.',
            'Evaluation-only scoring wrapper/final actual-count receipt and one bounded launcher.'],
        no_weight_content_rehash_in_this_preparation=True,
        selected_weight_hashes_are_from_original_clean_checkpoint_publication=True,
        new_scientific_evaluation='NOT_EVALUATED',
        provenance=dict(consumed_attempt=bind(PREP/'activation_consumption_v1.json'),
            stopped_events=bind(RUN/'events.jsonl'), original_plan=bind(PREP/'active_plan_v1.json'),
            publication_CPU_result=bind(ROOT/'logs/c010_endpoint_publication_CPU_20261106_v1/owner_result_v1.json')))
    OUT.mkdir()
    save('saved_endpoints_v1.json', endpoints)
    plan['saved_endpoints_binding'] = bind(OUT/'saved_endpoints_v1.json')
    save('evaluation_handoff_v1.json', plan)
    save('readback_v1.json', dict(status='PASS_METADATA_HANDOFF_ONLY', source_bindings=sources,
        preserved_v5_bindings=preserved, checkpoint_size_checks=stat_checks,
        paired_initial_restoration_fields_equal=True,
        consumed_attempt_left_unchanged=True, new_backend_overrides_only='_save_json',
        plan_binding=bind(OUT/'evaluation_handoff_v1.json'),
        fresh_evaluation_runner_implemented=False, execution_enabled=False,
        research_payload_reads=0, model_calls=0, optimizer_updates=0, new_quality_scores=0,
        automatic_retry=False, new_training_attempt_queued=False))
    print(json.dumps(dict(status=plan['status'], clean_checkpoints=len(checkpoints),
        selected_endpoints=list(endpoints), model_calls=0, optimizer_updates=0)))


if __name__ == '__main__':
    main()
