"""Bounded new-code tests only: integers/JSON and scalar CPU AD.

Never loads a checkpoint/bank, constructs a model, generates motion, creates
Adam, calls optimizer.step, launches a worker, or reruns the old interface suite.
"""
from pathlib import Path
import argparse
import ast
import copy
import hashlib
import json
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_control_driver import (
    Ledger, RECIPES, PROTOCOL_SHA256, PROTOCOL, load_protocol, tasks, drive, rehearse)
from utils import c010_es_control_evaluation as ev
from utils import c010_arm_screen_gate as old

OUT = ROOT/'logs/c010_es_control_implementation_20261025'


def sha(value):
    return hashlib.sha256(str(value).encode('utf8')).hexdigest()


def binding(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def save(name, value):
    with (OUT/name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def fixture(plan, rehearsal):
    def metric(row, seed, ratio, candidate):
        return dict(native173={k: ratio for k in old.native_fields()},
            segment_errors={k: ratio for k in old.segment_fields()},
            world_hand_errors={k: ratio for k in old.world_fields()},
            self_motion={k: dict(prediction_energy=ratio, target_energy=1.) for k in old.self_fields()},
            target_sha256=sha(row['clip']+'/target'), conditions_sha256=sha(row['clip']+'/conditions'),
            noise_sha256=sha((row['clip'], seed)), capture_sha256=sha((row['clip'], seed, ratio, candidate)))
    cases = {}
    for recipe, ratio in zip(RECIPES, (.81, .64)):
        cases[recipe] = [dict(clip=row['clip'], seed=seed, source_speaker_id=row['source_speaker_id'],
            window_indices=row['window_indices'], endpoint_update=8, protected_values_equal=True,
            protected_coverage=dict(committed=60*168, history=3*20*168, stages=4*200*34*168),
            baseline=metric(row, seed, 1., False), candidate=metric(row, seed, ratio, True))
            for row in plan['data']['development'] for seed in row['noise_seeds']]
    monitors = [dict(recipe=recipe, step=step, source_index=m['source_index'], pair_seed=m['pair_seed'],
        attraction=1., repulsion=.2, full_ES=.8, labels_read_after_both_returns=True)
        for recipe, steps in (('shared', [0]), (RECIPES[0], [4, 8]), (RECIPES[1], [4, 8]))
        for step in steps for m in plan['common']['train_monitor']['fixed_conditions']]
    runtime = dict(evidence_kind='synthetic_fixture', errors=[], resources_closed=True,
        discarded_smoke_updates=0, candidate_full_history_gradient=True, reference_independent=True,
        parent_parameters_and_buffers_unchanged=True, input_payload_bindings_verified=True,
        shared_zero_bank_identity_verified=True, owner_tree_identity_verified=True,
        owner_seconds=2., worker_seconds=1., peak_GPU_allocated_bytes=0, peak_GPU_reserved_bytes=0,
        peak_tree_RSS_bytes=0, output_bytes=0, log_bytes=0,
        phase_seconds={k:.1 for k in ('shared', RECIPES[0]+'/train', RECIPES[1]+'/train',
                                      RECIPES[0]+'/development', RECIPES[1]+'/development')},
        tasks=rehearsal['completed'], actual_full_field_calls_including_recompute=192000,
        optimizer_updates=dict.fromkeys(RECIPES, 8), monitors=monitors,
        initializations={recipe: dict(head_sha256=sha('same_zero_head'),
            parent_model_sha256=plan['common']['parent']['expected_model_state_sha256_from_archive'],
            adam_state_empty=True, zero_last_affine=True, trainable_parameters=34392,
            optimizer_instance=recipe+'/fixture_optimizer') for recipe in RECIPES})
    return dict(schema=ev.SCHEMA, protocol_sha256=PROTOCOL_SHA256, origin='synthetic_fixture',
        precision='float32', definition=copy.deepcopy(ev.DEFINITION),
        parent_checkpoint_sha256=plan['common']['parent']['expected_checkpoint_sha256_from_archive'],
        motion_cache_id=plan['data']['motion_cache_id'], runtime=runtime, recipes=cases)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    OUT = parser.parse_args().out.resolve()
    OUT.mkdir(exist_ok=False)
    plan = load_protocol()
    files = [ROOT/'utils'/name for name in ('c010_es_control_objective.py', 'c010_es_control_driver.py',
             'c010_es_control_evaluation.py', 'c010_es_control_capture.py')]+[Path(__file__)]
    for p in files:
        compile(p.read_text('utf8'), str(p), 'exec')
    for item in plan['source_bindings']:
        assert binding(Path(item['path'])) == item, item['path']
    protected = {'article/thesis_draft.md':'35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a',
        'article/experiment_results.md':'b9f0f6141b2a0f67d5c7e5645df718cee95cb4817d47dc1fcb2e4daef7b5048f',
        'logs/c010_arm_eight_update_screen_20261025/actual_run/gate_result_inclusive_timing_v2.json':
            'b7e9e6dc116014a9838b3526fb5c3a29568efa97f437c3ec1c38e3e7739edbcf'}
    for name, expected in protected.items():
        assert binding(ROOT/name)['sha256'] == expected
    tests = []
    def passed(name, **evidence):
        tests.append(dict(name=name, passed=True, **evidence))
    schedule = tasks(plan)
    rehearsal = rehearse(plan)
    assert not rehearsal['failure'] and rehearsal['cleanup_callback_called']
    assert rehearsal['simulated_fields'] == 192000 and rehearsal['simulated_updates'] == dict.fromkeys(RECIPES, 8)
    assert len([t for t in schedule if t.kind == 'monitor' and t.step == 0]) == 4
    assert [(t.recipe, t.step) for t in schedule if t.kind == 'restore_endpoint'] == [(r, 8) for r in RECIPES]
    assert [(t.recipe, t.step) for t in schedule if t.kind == 'reset'] == [(r, 0) for r in RECIPES]
    passed('complete_new_schedule_shared0_and_two_fresh_resets', tasks=len(schedule), simulated_fields=192000)
    class Bomb:
        def perform(self, *args):
            raise AssertionError('Disabled drive touched backend')
        def close(self, *args):
            raise AssertionError('Disabled drive touched cleanup')
    try:
        drive(plan, Bomb(), ledger=None)
        raise AssertionError('Disabled drive accepted')
    except ValueError as exc:
        assert 'disabled' in str(exc)
    passed('disabled_public_drive_rejects_before_backend_or_optimizer')
    edited = copy.deepcopy(plan)
    edited.update(execution_enabled=True, execution_ready=True, training_authorized_by_this_spec=True)
    try:
        drive(edited, Bomb(), ledger=None)
        raise AssertionError('Edited execution flags bypassed frozen protocol')
    except ValueError as exc:
        assert 'SHA-bound' in str(exc)
    passed('editing_in_memory_flags_cannot_enable_frozen_protocol')
    target = next(t for t in schedule if t.kind == 'update' and t.recipe == RECIPES[1] and t.step == 2)
    failed = rehearse(plan, fail_at=target.index)
    assert failed['failure'] and failed['cleanup_callback_called']
    assert failed['simulated_updates'] == {RECIPES[0]:8, RECIPES[1]:1}
    assert len(failed['completed']) == target.index  # no task retry/followup/development
    passed('B_interruption_preserves_A_and_partial_B_without_retry')
    clock = [0.]
    ledger = Ledger(plan, start=0., clock=lambda: clock[0])
    for task in schedule[:2]:
        ledger.begin(task); ledger.finish()
    ledger.begin(schedule[2])
    for _ in range(3200): ledger.field()
    try:
        ledger.field(); raise AssertionError('Extra field accepted')
    except ValueError as exc:
        assert 'cap' in str(exc)
    assert ledger.total == 3200
    passed('field_cap_checked_before_extra_model_attempt')
    try:
        ledger.before_update(); raise AssertionError('Monitor update accepted')
    except ValueError: pass
    passed('monitor_cannot_perform_optimizer_update')
    ledger.finish()
    task = schedule[3]; ledger.begin(task)
    clock[0] = plan['limits']['shared_initial_monitor_seconds']
    try:
        ledger.field(); raise AssertionError('Phase deadline reset')
    except ValueError as exc: assert 'deadline' in str(exc)
    passed('phase_deadline_shared_across_tasks')
    stopped = rehearse(plan, clock=lambda: float(plan['limits']['worker_seconds']))
    assert stopped['failure'] and stopped['cleanup_callback_called'] and not stopped['completed']
    passed('absolute_deadline_includes_initialization')
    stopped = rehearse(plan, cancelled=lambda: True)
    assert stopped['failure'] and stopped['cleanup_callback_called'] and stopped['simulated_fields'] == 0
    passed('cancel_before_first_action_has_cleanup_without_calls')
    payload = fixture(plan, rehearsal)
    result = ev.evaluate(payload, plan)
    assert result['status'] == 'SYNTHETIC_TEST_ONLY'
    assert result['decision'] == 'FINITE_INCREMENTAL_REPULSION_SUPPORT_ONLY', result.get('errors')
    check = next(c for c in result['B_vs_A']['core_checks'] if c['metric'] == 'gesture_jerk/interior/left_arm')
    assert abs(check['baseline']-.9) < 1e-12 and abs(check['candidate']-.8) < 1e-12
    passed('synthetic_benefit_uses_energy_pooled_RMS_and_never_real_status')
    def malformed(name, mutate):
        p = copy.deepcopy(payload); mutate(p)
        r = ev.evaluate(p, plan)
        assert r['decision'] == 'INCOMPLETE_OR_RUNTIME_STOP', (name, r['decision'])
        assert r['default_promotion'] is False
        passed(name, rejection=r['errors'][0])
    malformed('missing_B_case_rejected', lambda p: p['recipes'][RECIPES[1]].pop())
    malformed('legacy_protocol_SHA_rejected', lambda p: p.update(protocol_sha256=old.PROTOCOL_SHA256))
    malformed('step4_selection_rejected', lambda p: p['recipes'][RECIPES[1]][0].update(endpoint_update=4))
    malformed('cross_recipe_reference_mismatch_rejected', lambda p:
              p['recipes'][RECIPES[1]][0]['baseline'].update(capture_sha256=sha('wrong reference')))
    malformed('nan_metric_rejected', lambda p:
              p['recipes'][RECIPES[1]][0]['candidate']['native173'].update({next(iter(old.native_fields())):float('nan')}))
    malformed('same_optimizer_instance_rejected', lambda p: p['runtime']['initializations'][RECIPES[1]].update(
        optimizer_instance=p['runtime']['initializations'][RECIPES[0]]['optimizer_instance']))
    malformed('extra_update_rejected', lambda p: p['runtime']['optimizer_updates'].update({RECIPES[1]:9}))
    malformed('missing_task_receipt_rejected', lambda p: p['runtime']['tasks'].pop())
    malformed('fixture_runtime_cannot_masquerade_as_observed', lambda p: p.update(origin='prospective_run'))
    malformed('cross_seed_label_changed_rejected', lambda p:
        p['recipes'][RECIPES[0]][1]['baseline'].update(target_sha256=sha('different label')))
    bad = copy.deepcopy(payload)
    bad['recipes'][RECIPES[1]][0]['candidate']['world_hand_errors'][next(iter(old.world_fields()))] = 1.001
    r = ev.evaluate(bad, plan)
    assert r['recipes'][RECIPES[1]]['gate_decision'] == 'REGRESSION_STOP' and not r['B_vs_A']['incremental_support']
    assert r['decision'] == 'BENEFIT_WITH_REMAINING_REGRESSIONS_NO_PROMOTION'
    passed('one_world_cost_regression_blocks_aggregate_benefit')
    bad = copy.deepcopy(payload)
    bad['recipes'][RECIPES[1]][0]['protected_values_equal'] = False
    r = ev.evaluate(bad, plan)
    assert r['recipes'][RECIPES[1]]['gate_decision'] == 'REGRESSION_STOP' and not r['B_vs_A']['incremental_support']
    passed('protected168_value_failure_blocks_quality_pass')
    same = copy.deepcopy(payload); same['recipes'][RECIPES[1]] = copy.deepcopy(same['recipes'][RECIPES[0]])
    r = ev.evaluate(same, plan)
    assert r['decision'] == 'B_QUALIFIED_WITHOUT_CLEAR_INCREMENTAL_SUPPORT'
    passed('equal_good_endpoints_do_not_attribute_gain_to_repulsion')
    zero = copy.deepcopy(payload)
    for recipe in RECIPES:
        for row in zero['recipes'][recipe]:
            for name in ('baseline', 'candidate'):
                for field in old.ARMS:
                    row[name]['self_motion']['gesture_jerk/interior/'+field]['prediction_energy'] = 0.
    r = ev.evaluate(zero, plan)
    assert all(x['gate_decision'] == 'NO_MEANINGFUL_JOINT_GAIN_STOP' for x in r['recipes'].values())
    passed('zero_baseline_jerk_does_not_manufacture_five_percent_gain')
    zero = copy.deepcopy(payload)
    for recipe in RECIPES:
        for row in zero['recipes'][recipe]:
            for name in ('baseline', 'candidate'):
                for arm in old.ARMS:
                    row[name]['native173'][old.FULL_AMPLITUDE+arm] = 0.
    r = ev.evaluate(zero, plan)
    assert r['decision'] == 'FINITE_INCREMENTAL_REPULSION_SUPPORT_ONLY'
    assert all(c.get('zero_baseline_preserved') for c in r['recipes'][RECIPES[1]]['benefit_checks']
               if c['metric'].startswith(old.FULL_AMPLITUDE))
    passed('original_zero_amplitude_error_preservation_rule_retained')
    # Only new scalar selection and guard paths below; no executor.run fixture.
    import torch
    from utils.c010_conditional_endpoint_pair import ConditionalEndpointPair
    from utils.c010_es_control_objective import selected_head_gradients
    calls = [0]
    def make_pair(stale=False, nan=False):
        p = torch.tensor(2., dtype=torch.float32, requires_grad=True)
        residual = SimpleNamespace(parameters=lambda: iter((p,)))
        executor = SimpleNamespace(residual=residual, _unchanged_parents=lambda: None)
        pair = ConditionalEndpointPair(executor, ({'counts':{}}, {'counts':{}}),
            SimpleNamespace(attraction=p.square(), score=p.square()-3*p if not nan else p*float('nan')),
            None, {}, ((p, p._version, p.detach().clone()),), time.monotonic()+30, None)
        if stale:
            with torch.no_grad(): p.add_(1.)
        return pair, p
    original = torch.autograd.grad
    def counted(*args, **kwargs):
        calls[0] += 1
        return original(*args, **kwargs)
    with patch.object(torch.optim, 'Adam', side_effect=AssertionError('No Adam construction in tests')), \
            patch.object(torch.autograd, 'grad', side_effect=counted):
        for recipe, expected in zip(RECIPES, (4., 1.)):
            pair, p = make_pair(); before = calls[0]
            readout = selected_head_gradients(pair, recipe)
            assert float(readout['gradients'][0]) == expected and calls[0]-before == 1
            assert p.item() == 2. and p.grad is None
            try:
                pair.head_gradients(); raise AssertionError('Legacy second VJP accepted')
            except ValueError: pass
        passed('selected_attraction4_vs_full1_exactly_one_scalar_VJP_each', scalar_AD_calls=calls[0])
        pair, p = make_pair(stale=True); before = calls[0]
        try:
            selected_head_gradients(pair, RECIPES[0]); raise AssertionError('Stale head accepted')
        except ValueError: pass
        assert calls[0] == before and pair.consumed
        passed('stale_head_rejected_before_autodiff')
        pair, p = make_pair(nan=True)
        try:
            selected_head_gradients(pair, RECIPES[1]); raise AssertionError('Nonfinite objective accepted')
        except ValueError: pass
        assert calls[0] == before and pair.consumed
        passed('nonfinite_scalar_rejected_before_autodiff_no_retry')
        pair, p = make_pair()
        try:
            selected_head_gradients(pair, 'typo'); raise AssertionError('Unknown recipe accepted')
        except ValueError: pass
        assert not pair.consumed and calls[0] == before
        passed('unknown_recipe_never_defaults_to_full_ES')
    assert not torch.cuda.is_initialized()
    assert not any(n.split('.')[0] in ('models', 'trainers', 'datasets') for n in sys.modules)
    # Fresh code only; source-bound prior modules and science artifacts intact.
    for item in plan['source_bindings']:
        assert binding(Path(item['path'])) == item
    for name, expected in protected.items():
        assert binding(ROOT/name)['sha256'] == expected
    save('synthetic_schedule_v1.json', rehearsal)
    save('synthetic_evidence_v1.json', payload)
    save('synthetic_decision_v1.json', result)
    save('offline_review_v1.json', dict(status='NEW_CODE_OFFLINE_CHECKS_PASS_NOT_RUNTIME_ADMISSION',
        tests=tests, passed=len(tests), protocol=binding(PROTOCOL), new_code_bindings=[binding(f) for f in files],
        scalar_CPU_autodiff_calls=calls[0], real_model_VJPs=0, model_calls=0, new_motion=0,
        optimizer_instances=0, optimizer_updates=0, bank_or_checkpoint_content_reads=0,
        CUDA_initialized=False, execution_enabled=False, execution_ready=False,
        actual_quality_evaluated=False, old_tests_rerun=False,
        still_required=['owned process watchdog/resource and input-content adapter',
                        'future runtime integration verification under a separately enabled protocol'], queued_actions=[]))
    print(json.dumps(dict(status='NEW_CODE_OFFLINE_CHECKS_PASS_NOT_RUNTIME_ADMISSION', passed=len(tests),
        scalar_CPU_autodiff_calls=calls[0], model_calls=0, optimizer_updates=0, execution_enabled=False), indent=2))


if __name__ == '__main__':
    main()
