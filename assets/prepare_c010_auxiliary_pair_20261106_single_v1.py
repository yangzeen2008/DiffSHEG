"""Bind the newly confirmed attempt; preserve the consumed November 3 attempt."""
import ast
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = '20261103_single_v1'
NEW = '20261106_single_v1'
PREP = ROOT/'logs'/('c010_auxiliary_pair_launch_'+NEW)
OUT = ROOT/'logs'/('c010_auxiliary_pair_real_'+NEW)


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
    old_prep = ROOT/'logs'/('c010_auxiliary_pair_launch_'+OLD)
    assert not PREP.exists() and not OUT.exists(), 'Exclusive newly confirmed attempt'
    consumed = read(old_prep/'activation_consumption_v1.json')
    assert consumed['status'] == 'SINGLE_ATTEMPT_CONSUMED_ADMISSION_STOP_NO_RELAUNCH'
    assert (old_prep/'exclusive_launch_claim_v1.json').is_file()
    local = read(ROOT/'logs/c010_local_asset_handoff_CPU_20261106/final_handoff_v1.json')
    assert local['status'] == 'LOCAL_ASSET_HANDOFF_COMPLETE_NO_TRAINING'
    review = read(old_prep/'source_admission_readback_v1.json')
    for row in review['sources']:
        assert binding(row['path']) == row
    old_paths = [ROOT/'assets'/name for name in (
        'c010_owned_runtime_control_'+OLD+'.py', 'c010_owned_backend_'+OLD+'.py',
        'run_c010_auxiliary_pair_'+OLD+'.py')]
    preserved = [binding(p) for p in old_paths]
    preserved += [binding(p) for p in old_prep.iterdir() if p.suffix == '.json']
    preserved += [binding(ROOT/'assets'/name) for name in (
        'c010_owned_runtime_control_v2.py', 'c010_owned_backend_v2.py')]
    sources = []
    replacements = {}
    for old_path in old_paths:
        new_path = old_path.with_name(old_path.name.replace(OLD, NEW))
        assert not new_path.exists()
        old_source = old_path.read_text(encoding='utf-8')
        source = old_source.replace(OLD, NEW)
        restored = source.replace(NEW, OLD)
        assert ast.dump(ast.parse(restored)) == ast.dump(ast.parse(old_source))
        compile(source, str(new_path), 'exec')
        with new_path.open('x', encoding='utf-8', newline='\n') as f:
            f.write(source)
        row = binding(new_path)
        sources.append(row)
        replacements[str(old_path)] = row
    plan = copy.deepcopy(read(old_prep/'active_plan_v1.json'))
    for key in ('entry_source', 'backend_source', 'launcher', 'launcher_source'):
        plan[key] = replacements[plan[key]['path']]
    plan['runtime_source_bindings'] = [replacements.get(row['path'], row) for row in plan['runtime_source_bindings']]
    plan['activation_id'] = 'c010_auxiliary_pair_'+NEW
    plan['output'] = plan['output_root'] = str(OUT)
    plan['authorization_interpretation'] = 'Current continuation directly answers the explicit start-now question for one new fixed pair; no consumed permission reused'
    assert all(plan[k] is True for k in ('execution_enabled', 'training_authorized', 'execution_ready', 'stage_bridge_enabled'))
    assert plan['owner_budget']['owner_total_seconds'] == 7200
    assert plan['backend_spec']['fixed_scope']['updates_per_arm'] == 755
    for row in preserved:
        assert binding(row['path']) == row
    PREP.mkdir()

    def save(name, value):
        raw = json.dumps(value, indent=2, allow_nan=False).encode()
        assert len(raw) <= 1 << 20
        with (PREP/name).open('xb') as f:
            f.write(raw)

    save('authorization_context_v1.json', dict(
        origin='CURRENT_DIRECT_START_QUESTION_RESPONSE',
        assistant_question='\u73b0\u5728\u662f\u5426\u5f00\u59cb\u8fd9\u4e00\u6b21\u4e5d\u9879\uff0f\u56db\u9879\u914d\u5bf9\u8bad\u7ec3\uff1a\u4e24\u7ec4\u5404755\u6b21\u66f4\u65b0\uff0c\u603b\u9650\u65f6120\u5206\u949f\uff0c\u5f02\u5e38\u5373\u505c\u3001\u4e0d\u81ea\u52a8\u91cd\u8bd5\uff1f',
        user_answer='\u7ee7\u7eed\u63a8\u8fdb',
        interpretation=plan['authorization_interpretation'],
        no_claim_user_literal_said_start_word=True, old_attempt_consumed_and_preserved=True,
        limitation='This newly named attempt only; no retry/resume/extension/smoke'))
    save('active_plan_v1.json', plan)
    save('single_attempt_permit_v1.json', dict(explicit_current_plan_start=True, single_attempt=True,
        protocol_sha256=digest(plan), output_root=str(OUT),
        named_scope='two arms755updates each; total7200seconds; no smoke/retry/resume/extensions'))
    save('source_admission_readback_v1.json', dict(
        status='NEW_NAMED_ATTEMPT_BOUND_NOT_YET_LAUNCHED', compiled_sources=3,
        scope_changes_only='Named attempt identifier, source bindings and output root',
        numerical_and_control_AST_unchanged_after_identifier_normalization=True,
        sources=sources, preserved_old_bindings=preserved,
        model_calls=0, optimizer_updates=0, actual_owner_launches=0,
        old_permission_reused=False, automatic_retry=False))
    print(json.dumps(dict(status='NEW_SINGLE_ATTEMPT_PREPARED', output=str(OUT),
        launcher=sources[2]['path'], plan_digest=digest(plan), previous_attempt_preserved=True)))


if __name__ == '__main__':
    main()
