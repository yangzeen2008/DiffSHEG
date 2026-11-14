"""Synthetic owner routing: two arms on success, halt on possible partial step.

All Popen, registration, process controls, GPU and host probes are mocked.
Synthetic packet counters never certify real training.
"""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from assets import c010_antithetic_minimum_update_once_v1 as E
import psutil
import shutil


def scenario(root, partial):
    root.mkdir()
    plan = E.B.bound_json(E.B.binding(E.PLAN))
    definition = E.B.bound_json(plan['services_definition'])
    p = root/'definition.json'
    with p.open('x', encoding='utf-8') as f: json.dump(definition, f)
    c = dict(definition_binding=E.B.binding(p), output_root=str(root/'run'), scope='CPU_MOCK_OWNER_ONLY')
    p = root/'context.json'
    with p.open('x', encoding='utf-8') as f: json.dump(c, f)
    contracts, launches = [], []
    def launch(command, **kwargs):
        assert kwargs['env']['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
        launches.append(command)
        return types.SimpleNamespace(pid=500+len(launches), poll=lambda: 0, wait=lambda **kw: 0)
    def register(child, wr, contract, controls, known, deadline):
        contracts.append(copy.deepcopy(contract))
        assert contract['schema'] == 'c010_minimum_update_scope_v1' and contract['per_arm'] == E.PER_ARM
        assert contract['training_authorized'] is True and not contract['generation_authorized']
        expected = dict(stage=contract['stage'], nonce=contract['nonce'], contract_sha256=E.canonical_sha(contract))
        return dict(pid=child.pid, create_time=float(child.pid), **expected), dict(pid=child.pid, create_time=float(child.pid)), expected
    def monitor(supervisor, job, controls, **kwargs):
        expected = kwargs['expected']; arm = expected['stage'].removeprefix('MINSTEP_')
        native = copy.deepcopy(E.NATIVE)
        if partial:
            native.update(steps_completed=0, possible_partial_step=True, actual_research_updates=0)
        value = dict(status='STOP' if partial else 'COMPLETE_MINIMUM_UPDATE_TECHNICAL_ACCEPTANCE_ONLY',
            worker=dict(pid=job.child.pid, create_time=float(job.child.pid)), **expected,
            observed_counters=native, API_counts=E.API, error=None if not partial else dict(type='CPU_FAKE_PARTIAL', message='mock'),
            result=dict(restore_anchor=dict(model='same_original_parent', Adam_step=1510)),
            known_completed_updates=0 if partial else 1, possible_partial_step=partial,
            actual_updates_certified=None if partial else 1, generation=0, quality_scores=0)
        E.write_packet(job.worker_root/'completion.json', value)
        return dict(status='STOP' if partial else 'PASS_STAGE_HANDOFF_ONLY', cleanup_errors=[],
                    exits=dict(all_recorded_owned_identities_exited=True), synthetic_fixture=True)
    with patch.object(E, 'validate_activation', return_value=None), \
         patch.object(E, 'actual_identity', return_value=dict(current=dict(pid=101, create_time=1.))), \
         patch.object(E.subprocess, 'run', return_value=types.SimpleNamespace(stdout='16384\n')), \
         patch.object(E.subprocess, 'Popen', side_effect=launch), \
         patch.object(psutil, 'virtual_memory', return_value=types.SimpleNamespace(available=32<<30)), \
         patch.object(shutil, 'disk_usage', return_value=types.SimpleNamespace(free=16<<30)), \
         patch.object(E, 'original_process_controls', return_value=types.SimpleNamespace()), \
         patch.object(E, 'registration_body', return_value=register), \
         patch.object(E, 'minimum_monitor', return_value=monitor), \
         contextlib.redirect_stdout(io.StringIO()):
        result = E.owner(p)
    if partial:
        assert result['status'] == 'STOP' and len(launches) == 1 and len(contracts) == 1
        assert result['known_completed_updates'] == 0 and result['possible_partial_step'] is True
        assert result['actual_updates_certified'] is None and not (Path(c['output_root'])/'MINSTEP_AT').exists()
    else:
        assert result['status'] == 'PASS_MINIMUM_UPDATE_TECHNICAL_ACCEPTANCE' and len(launches) == 2
        assert [c['stage'] for c in contracts] == ['MINSTEP_I', 'MINSTEP_AT']
        assert contracts[0]['nonce'] != contracts[1]['nonce'] and contracts[0]['root'] != contracts[1]['root']
        assert contracts[0]['owner_started'] == contracts[1]['owner_started']
        assert result['common_restore_anchor_matches'] and result['known_completed_updates'] == result['actual_updates_certified'] == 2
        assert result['possible_partial_step'] is False
    assert result['automatic_retry'] is False and result['generation'] == result['quality_scores'] == 0
    return dict(status=result['status'], arm_launches_mocked=len(launches), partial_case=partial,
                all_execution_and_counter_claims_synthetic=True)


def main():
    root = ROOT/'logs/c010_antithetic_minimum_update_bridge_CPU_20261107_v1'
    cases = [scenario(root/'owner_success_fixture', False), scenario(root/'owner_partial_fixture', True)]
    assert 'torch' not in sys.modules
    assert not (ROOT/'logs/c010_antithetic_minimum_update_real_20261107_once_v1').exists()
    value = dict(status='PASS_NEW_OWNER_ROUTING_AND_PARTIAL_BOOKKEEPING_CPU_ONLY', check_count=2,
                 cases=cases, real_processes_launched=0, real_GPU_queries=0,
                 real_model_calls=0, real_VJPs=0, real_updates=0, Torch_imported=False,
                 old_suites_rerun=0, training_activated=False, automatic_retry=False, queue=[])
    with (root/'owner_routing_v1.json').open('x', encoding='utf-8') as f: json.dump(value, f, indent=2)
    print(json.dumps(value))


if __name__ == '__main__': main()
