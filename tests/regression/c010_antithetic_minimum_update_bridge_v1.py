"""New synthetic handoff tests, no real worker, Torch, gradient or update."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets import c010_antithetic_minimum_update_once_v1 as E


def rejected(fn):
    try: fn()
    except Exception: return
    raise AssertionError('Expected rejection')


def fixture_packet(root):
    wr = root/'MINSTEP_I'; (wr/'evidence').mkdir(parents=True)
    snap = wr/'evidence/minimum_update_I.tar'; snap.write_bytes(b'CPU_SYNTHETIC_ONLY')
    expected = dict(stage='MINSTEP_I', nonce='new-fixture', contract_sha256='a'*64)
    worker = dict(pid=404, create_time=4.)
    value = dict(status='COMPLETE_MINIMUM_UPDATE_TECHNICAL_ACCEPTANCE_ONLY', worker=worker,
        error=None, observed_counters=copy.deepcopy(E.NATIVE), API_counts=copy.deepcopy(E.API),
        known_completed_updates=1, possible_partial_step=False, actual_updates_certified=1,
        generation=0, quality_scores=0, **expected)
    value['result'] = dict(worker=worker, counters=copy.deepcopy(E.NATIVE), arm='I', family=str(root),
        restore_anchor=dict(Adam_step=1510), Adam_step=1511, completed_epoch=False,
        clean_update_boundary=True, automatic_resume=False,
        entry_model='before_model', updated_model='after_model',
        entry_Adam='before_Adam', updated_Adam='after_Adam',
        entry_parameters='before_parameters', updated_parameters='after_parameters',
        bn_entry=dict(exp=10, ges=10), bn_after=dict(exp=12, ges=12), updates=1, generation=0, quality_scores=0,
        snapshot=dict(path=str(snap), bytes=snap.stat().st_size, sha256=hashlib.sha256(snap.read_bytes()).hexdigest()))
    return wr, expected, value


def main():
    root = ROOT/'logs/c010_antithetic_minimum_update_bridge_CPU_20261107_v1'
    root.mkdir(exist_ok=False)
    plan = E.B.bound_json(E.B.binding(E.PLAN))
    original = E.B.bound_json(plan['services_definition'])
    definition = copy.deepcopy(original)
    definition['source_bindings'][E.ENTRY] = E.B.binding(ROOT/E.ENTRY)['sha256']
    definition['read_files'] = sorted(set(original['read_files']+[str(ROOT/E.ENTRY)]))
    context = dict(scope='ONE_MINIMUM_UPDATE_TECHNICAL_ACCEPTANCE', user_instruction='继续推进',
        standing_user_instruction='CPU synthetic validation only, not a live role', single_attempt=True,
        automatic_retry=False, expected_total=E.TOTAL, training_authorized=True, minimum_update_only=True,
        generation_authorized=False, scoring_authorized=False, prepared_plan_binding=E.B.binding(E.PLAN),
        output_root=plan['output_root'], definition_sha256=E.canonical_sha(definition), activation_created=False)
    E.validate_activation(context, definition)
    inactive = copy.deepcopy(context); inactive['user_instruction'] = None
    rejected(lambda: E.validate_activation(inactive, definition))
    zero = copy.deepcopy(context); zero['scope'] = 'ONE_NEW_LEARNING_PATH_ZERO_UPDATE_ACCEPTANCE'
    rejected(lambda: E.validate_activation(zero, definition))
    expanded = copy.deepcopy(definition); expanded['limits']['total_seconds'] += 1
    expanded_context = copy.deepcopy(context); expanded_context['definition_sha256'] = E.canonical_sha(expanded)
    rejected(lambda: E.validate_activation(expanded_context, expanded))
    checks = ['exact_new_definition_and_scope_inactive_old_probe_expansion_rejected']
    before_grant = E.B.register.__code__.co_consts
    registration = E.registration_body()
    assert registration.__code__.co_code == E.B.register.__code__.co_code
    assert E.B.register.__code__.co_consts == before_grant
    assert 'c010_minimum_update_grant_v1' in registration.__code__.co_consts
    assert 'ONE_ORIGINAL_ADAM_UPDATE' in registration.__code__.co_consts
    checks.append('registration_only_two_grant_constants_changed_old_function_unchanged')
    wr, expected, packet = fixture_packet(root)
    class FixtureJob(E.MinimumJob): synthetic_only = True
    registration_packet = dict(pid=404, create_time=4., **expected)
    child = types.SimpleNamespace(pid=303, poll=lambda: 0, wait=lambda **kwargs: 0)
    job = FixtureJob(child, wr, root, registration_packet, dict(pid=303, create_time=3.), expected)
    E.write_packet(wr/'completion.json', packet)
    assert job.validate_completion(expected) == packet
    checks.append('exact_synthetic_clean_boundary_completion_accepted')
    # Each mutation only changes the in-memory reader; no process is launched.
    from unittest.mock import patch
    mutations = [
        ('old_probe_status', lambda v: v.update(status='COMPLETE_ZERO_UPDATE_LEARNING_PATH_ACCEPTANCE_ONLY')),
        ('no_parameter_change', lambda v: v['result'].update(updated_parameters=v['result']['entry_parameters'])),
        ('partial_update', lambda v: v.update(possible_partial_step=True, actual_updates_certified=None)),
        ('completed_epoch_claim', lambda v: v['result'].update(completed_epoch=True)),
        ('extra_VJP', lambda v: v['API_counts'].update(grad_attempts=5)),
        ('old_stage_token', lambda v: v.update(stage='PROBE_I')),
    ]
    for name, mutate in mutations:
        changed = copy.deepcopy(packet); mutate(changed)
        with patch.object(E, 'read_packet', return_value=changed): rejected(lambda: job.validate_completion(expected))
    checks.append('six_new_completion_substitutions_rejected')
    class Process:
        def __init__(self, pid, created, parents): self.pid, self.created, self._parents = pid, created, parents
        def create_time(self): return self.created
        def parents(self): return self._parents
    owner = Process(101, 1., [])
    launcher = Process(303, 3., [owner]); worker = Process(404, 4., [launcher, owner])
    controls = types.SimpleNamespace(synthetic_only=True,
        current_identity=lambda: dict(pid=101, create_time=1.),
        verify_descendant=lambda child, value: launcher if value['pid'] == 303 else worker,
        observe_tree=lambda child, known, enforce=False: 1024,
        stop_known=lambda known, deadline: None,
        _owned_exit_observation=lambda known: dict(all_recorded_owned_identities_exited=True,
            recorded_identities=len(known), rows=[]))
    telemetry = dict(**expected, sequence=1, cuda_allocated_bytes=0, cuda_reserved_bytes=0)
    job.read_telemetry = lambda: telemetry
    monitor = E.minimum_monitor(definition['source_bindings']['assets/c010_antithetic_pair_supervision_v1.py'])
    result = monitor(E.StageSupervisor(), job, controls, expected=expected, limits=E.Limits(**definition['limits']),
                     owner_started=0., clock=lambda: .2, sleep=lambda _: None)
    assert result['status'] == 'PASS_STAGE_HANDOFF_ONLY' and result['actual_research_updates'] == 0
    assert not result['cleanup_errors']
    checks.append('new_MINSTEP_monitor_synthetic_identity_and_completion_handoff')
    bad_expected = dict(expected, stage='PROBE_I')
    failed = monitor(E.StageSupervisor(), job, controls, expected=bad_expected, limits=E.Limits(**definition['limits']),
                     owner_started=0., clock=lambda: .2, sleep=lambda _: None)
    assert failed['status'] == 'STOP'
    checks.append('new_monitor_rejects_old_stage_without_promoting_STOP')
    assert 'torch' not in sys.modules and not Path(plan['output_root']).exists()
    # Real completion counters above are explicitly synthetic packet fields.
    value = dict(status='PASS_NEW_MINIMUM_UPDATE_BRIDGE_CPU_SYNTHETIC_ONLY', checks=checks,
        check_count=len(checks), completion_packet_is_synthetic=True, Torch_imported=False,
        real_processes_launched=0, real_model_calls=0, real_VJPs=0, real_updates=0,
        training_activated=False, generation=0, quality_scores=0, old_suites_rerun=0, automatic_retry=False, queue=[])
    with (root/'result_v1.json').open('x', encoding='utf-8') as f: json.dump(value, f, indent=2)
    print(json.dumps(value))


if __name__ == '__main__': main()
