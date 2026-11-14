"""Bind one newly confirmed v5-based attempt; never run the actors here."""
import ast
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ID = '20261106_single_v4'
PREP = ROOT/'logs'/('c010_auxiliary_pair_launch_'+ID)
OUT = ROOT/'logs'/('c010_auxiliary_pair_real_'+ID)


def read(path):
    path = Path(path)
    assert path.suffix == '.json' and path.stat().st_size <= 1 << 20
    return json.loads(path.read_text(encoding='utf-8'))


def binding(path):
    path = Path(path).resolve()
    assert path.suffix in ('.py', '.json') and path.stat().st_size <= 1 << 20
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def main():
    assert not PREP.exists() and not OUT.exists(), 'Exclusive new fixed-pair attempt'
    old = ROOT/'logs/c010_auxiliary_pair_launch_20261106_single_v3'
    assert read(old/'activation_consumption_v1.json')['status'] == 'SINGLE_ATTEMPT_CONSUMED_TRAINING_RSS_CAP_STOP_NO_RELAUNCH'
    source_receipt = ROOT/'logs/c010_dataset_mapping_boundary_20261106_v3/owner_result_v1.json'
    assert read(source_receipt)['status'] == 'PASS_ZERO_UPDATE_ACTUAL_DATASET_MAPPING_BOUNDARY'
    base_path = ROOT/'logs/c010_lmdb_mapping_integration_CPU_20261106/disabled_owned_runtime_plan_v5.json'
    plan = copy.deepcopy(read(base_path))
    assert all(plan[k] is False for k in ('execution_enabled', 'training_authorized', 'execution_ready', 'stage_bridge_enabled'))
    static = read(ROOT/'logs/c010_lmdb_mapping_integration_CPU_20261106/static_readback_v1.json')
    for row in static['sources'] + static['preserved_sources']:
        assert binding(row['path']) == row
    preserved = [binding(base_path), binding(source_receipt)] + static['sources'] + static['preserved_sources']
    preserved += [binding(p) for p in old.iterdir() if p.suffix == '.json']
    old_sources = read(old/'source_admission_readback_v1.json')['sources']
    preserved += old_sources
    for row in preserved:
        assert binding(row['path']) == row
    control_path = ROOT/'assets'/('c010_owned_runtime_control_'+ID+'.py')
    backend_path = ROOT/'assets'/('c010_owned_backend_'+ID+'.py')
    launcher_path = ROOT/'assets'/('run_c010_auxiliary_pair_'+ID+'.py')
    base_control = (ROOT/'assets/c010_owned_runtime_control_v5.py').read_text(encoding='utf-8')
    base_backend = (ROOT/'assets/c010_owned_backend_v5.py').read_text(encoding='utf-8')
    old_launcher = ROOT/'assets/run_c010_auxiliary_pair_20261106_single_v3.py'
    base_launcher = old_launcher.read_text(encoding='utf-8')
    named_gate = "    require(plan.get('activation_id')=='c010_auxiliary_pair_"+ID+"' and permit.get('output_root')==str(ROOT/'logs/c010_auxiliary_pair_real_"+ID+"'),'This named attempt only')\n"
    gate_anchor = "    require(LIVE_OWNED_RUNTIME_ENABLED,'OWNED_RUNTIME_DISABLED_SOURCE_ONLY')\n"
    assert base_control.count(gate_anchor) == 1
    control = base_control.replace('LIVE_OWNED_RUNTIME_ENABLED=False', 'LIVE_OWNED_RUNTIME_ENABLED=True')
    control = control.replace(gate_anchor, gate_anchor+named_gate)
    control = control.replace('from assets.c010_owned_backend_v5 import OwnedBackend',
                              'from assets.c010_owned_backend_'+ID+' import OwnedBackend')
    backend = base_backend.replace('from assets.c010_owned_runtime_control_v5 import',
                                   'from assets.c010_owned_runtime_control_'+ID+' import')
    launcher = base_launcher.replace('20261106_single_v3', ID)
    normalized = control.replace(named_gate, '').replace('LIVE_OWNED_RUNTIME_ENABLED=True', 'LIVE_OWNED_RUNTIME_ENABLED=False')
    normalized = normalized.replace('from assets.c010_owned_backend_'+ID+' import OwnedBackend',
                                    'from assets.c010_owned_backend_v5 import OwnedBackend')
    assert ast.dump(ast.parse(normalized)) == ast.dump(ast.parse(base_control))
    assert backend.replace('from assets.c010_owned_runtime_control_'+ID+' import',
                            'from assets.c010_owned_runtime_control_v5 import') == base_backend
    assert launcher.replace(ID, '20261106_single_v3') == base_launcher
    for path, source in ((control_path, control), (backend_path, backend), (launcher_path, launcher)):
        compile(source, str(path), 'exec')
        if path.exists():
            assert path.read_text(encoding='utf-8') == source, 'Existing unlaunched source must match exactly'
        else:
            with path.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(source)
    active = read(old/'active_plan_v1.json')
    activation_keys = {'training_authorized', 'execution_enabled', 'execution_ready', 'owner_budget', 'output', 'training_mapping_policy'}
    assert plan['backend_spec']['training_mapping_policy']['reads_per_mapping']==4096
    assert plan['backend_spec']['training_mapping_policy']['before_each_parent_restore'] is True
    assert {k:v for k,v in plan['backend_spec'].items() if k not in activation_keys} == {
        k:v for k,v in active['backend_spec'].items() if k not in activation_keys}
    for key in ('training_authorized', 'execution_enabled', 'execution_ready'):
        plan['backend_spec'][key] = True
    plan['backend_spec']['owner_budget'] = copy.deepcopy(active['backend_spec']['owner_budget'])
    plan['backend_spec']['output'] = str(OUT)
    replacements = {str(ROOT/'assets/c010_owned_runtime_control_v5.py'): binding(control_path),
                    str(ROOT/'assets/c010_owned_backend_v5.py'): binding(backend_path)}
    plan['runtime_source_bindings'] = [replacements.get(row['path'], row) for row in plan['runtime_source_bindings']]
    for key in ('execution_enabled', 'training_authorized', 'execution_ready', 'stage_bridge_enabled', 'runtime_literal_switch', 'execution_command_created'):
        plan[key] = True
    plan.update(schema='c010_auxiliary_pair_confirmed_single_attempt_v5', status='CONFIRMED_SINGLE_ATTEMPT_NOT_YET_LAUNCHED',
        activation_id='c010_auxiliary_pair_'+ID, owner_budget=copy.deepcopy(active['owner_budget']),
        output=str(OUT), output_root=str(OUT), entry_source=binding(control_path), backend_source=binding(backend_path),
        launcher=binding(launcher_path), launcher_source=binding(launcher_path),
        authorization_interpretation='Current continuation directly answers start-now v5 fixed-pair question; this new attempt only',
        whole_run_quality_preapproved=False, previous_consumed_attempt_binding=binding(old/'activation_consumption_v1.json'))
    assert plan['owner_budget']['owner_total_seconds'] == 7200
    assert plan['backend_spec']['fixed_scope']['updates_per_arm'] == 755
    assert all(any(row['path'].endswith(name) for row in plan['runtime_source_bindings']) for name in ('c010_windows_null_device_v1.py','c010_windows_pathlib_single_open_v1.py','c010_lmdb_mapping_cycle_v1.py','c010_lmdb_mapping_arm_reset_v1.py'))
    for row in preserved:
        assert binding(row['path']) == row
    PREP.mkdir()

    def save(name, value):
        raw = json.dumps(value, indent=2, allow_nan=False).encode()
        assert len(raw) <= 1 << 20
        with (PREP/name).open('xb') as stream:
            stream.write(raw)

    save('authorization_context_v1.json', dict(origin='CURRENT_DIRECT_START_QUESTION_RESPONSE',
        assistant_question='\u73b0\u5728\u662f\u5426\u5f00\u59cb\u57fa\u4e8ev5\u7684\u65b0\u4e00\u6b21\u56fa\u5b9a\u914d\u5bf9\u8bad\u7ec3\uff1a\u4e24\u7ec4\u5404755\u6b21\u66f4\u65b0\uff0c\u603b\u9650\u65f6120\u5206\u949f\uff0c\u5f02\u5e38\u5373\u505c\u3001\u4e0d\u81ea\u52a8\u91cd\u8bd5\uff1f',
        user_answer='\u7ee7\u7eed\u63a8\u8fdb', interpretation=plan['authorization_interpretation'],
        no_claim_user_literal_said_start_word=True, no_old_permission_reused=True))
    save('active_plan_v1.json', plan)
    save('single_attempt_permit_v1.json', dict(explicit_current_plan_start=True, single_attempt=True,
        protocol_sha256=digest(plan), output_root=str(OUT),
        named_scope='two arms755updates each; total7200seconds; no smoke/retry/resume/extensions'))
    save('source_admission_readback_v1.json', dict(status='V5_NAMED_SINGLE_ATTEMPT_READY_NOT_YET_LAUNCHED',
        compiled_sources=3, numerical_AST_unchanged=True, exact_NUL_guard_bound=True, single_audit_Path_open_adapter_bound=True,
        backend_activation_flags_budget_and_output_bound_to_this_attempt=True,
        fixed4096_mapping_policy_and_per_arm_reset_bound=True,
        sources=[binding(p) for p in (control_path, backend_path, launcher_path)], preserved_old_bindings=preserved,
        actual_owner_launches=0, optimizer_updates=0, old_permission_reused=False))
    print(json.dumps(dict(status='V5_NEW_SINGLE_ATTEMPT_PREPARED', launcher=str(launcher_path), output=str(OUT))))


if __name__ == '__main__':
    main()
