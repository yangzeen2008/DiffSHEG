"""Default CPU validation. --prepare tests the exact lifecycle; --execute is one inference attempt."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import c010_known_expression_pair_runtime_v1 as p


def token(plan_binding, remaining=1440):
    start = time.monotonic_ns()-int((1440-remaining)*10**9)
    return dict(parent_pid=os.getpid(), nonce=uuid.uuid4().hex, owner_start_ns=start,
                owner_deadline_ns=start+1440*10**9, plan_binding=plan_binding)


def prepare():
    p.c.framework_free()
    folder = ROOT/p.PREP; folder.mkdir(exist_ok=False)
    protocol = p.read(p.PROTOCOL)
    plan = dict(protocol_binding=p.bind(p.PROTOCOL), entry_bindings=[p.bind(s) for s in p.SOURCES],
                run_namespace=p.RUN, training_allowed=False, attempts=1, automatic_retry=False)
    plan_binding = p.save(folder, 'launch_plan_v1.json', plan)
    p.verify_plan(plan)
    for source in p.SOURCES:
        compile((ROOT/source).read_bytes(), source, 'exec', dont_inherit=True)
    unused, method = p.score_function()
    with (folder/'genuine_score_body_v1.py').open('x', encoding='utf8') as stream:
        stream.write(method+'\n')
    env = p.read(protocol['environment_binding']['path'])
    tests = []
    for mode in ('STOP', 'DEADLINE', 'HANG'):
        where = folder/mode; where.mkdir()
        t = token(plan_binding, 3 if mode == 'DEADLINE' else 1440)
        p.save(where, 'token_v1.json', t)
        result = p.owned(where, 'CPU', t, env, mode)
        if mode == 'HANG':
            p.require(len(result['errors']) == 1 and result['errors'][0]['message'] == 'C010_FORCED_GUARD_WATCHDOG', 'Exact forced-stop failure')
        else:
            p.require(not result['errors'] and p.read((where/'guard_result_v1.json').relative_to(ROOT).as_posix())['condition'] == ('C010_STOP' if mode == 'STOP' else 'C010_OWNER_DEADLINE'), 'Actual cooperative stop/deadline')
        p.require(result['resources_closed'], 'Guard original resources closed')
        tests.append(dict(mode=mode, resources_closed=True, seconds=result['seconds']))
    where = folder/'score_fixture'; where.mkdir()
    t = token(plan_binding); p.save(where, 'token_v1.json', t)
    result = p.owned(where, 'FIXTURE', t, env)
    p.require(not result['errors'] and result['resources_closed'], 'Real CPU scorer fixture exited and closed')
    fixture = p.read((where/'fixture_result_v1.json').relative_to(ROOT).as_posix())
    p.require(fixture['native173_parity'] and fixture['physical5985_parity'], 'Original saved-output scoring parity')
    p.verify_plan(plan)
    receipt = dict(status='PASS_EXACT_ENTRY_CPU_PREFLIGHT', guards=tests, CPU_score_fixture=fixture,
                   launch_plan_binding=plan_binding, entry_bindings=plan['entry_bindings'],
                   models_loaded=0, GPU_calls=0, optimizer_updates=0, ready_for_one_bounded_inference=True)
    p.save(folder, 'CPU_preflight_result_v1.json', receipt)
    print(json.dumps(dict(status=receipt['status'], guards=len(tests), ready=True)))


def execute():
    p.c.framework_free()
    receipt = p.read(p.PREP+'/CPU_preflight_result_v1.json')
    p.require(receipt['status'] == 'PASS_EXACT_ENTRY_CPU_PREFLIGHT' and receipt['ready_for_one_bounded_inference'], 'Exact preflight before any model')
    p.check(receipt['launch_plan_binding']); plan = p.read(receipt['launch_plan_binding']['path'])
    protocol = p.verify_plan(plan)
    folder = ROOT/p.RUN; folder.mkdir(exist_ok=False)  # Once-only attempt; never resume/retry.
    t = token(receipt['launch_plan_binding']); p.save(folder, 'token_v1.json', t)
    p.save(folder, 'run_consumed_v1.json', dict(action='ONE_ZERO_UPDATE_PAIRED_INFERENCE', training_allowed=False,
           maximum_full_network_calls=3200, maximum_updates=0, user_direction='Continue the fixed direction without additional training or questions'))
    env = p.read(protocol['environment_binding']['path'])
    outcome = dict(status='INFERENCE_NOT_COMPLETE', errors=[], model_updates=0)
    try:
        gpu = p.owned(folder, 'GPU', t, env)
        p.require(not gpu['errors'] and gpu['resources_closed'], 'GPU success and original resources closed before scoring')
        p.require(p.read(p.RUN+'/GPU_result_v1.json')['forwards'] == 3200, 'All fixed inference calls completed')
        cpu = p.owned(folder, 'CPU', t, env)
        p.require(not cpu['errors'] and cpu['resources_closed'], 'CPU scoring exit and original resources closed')
        outcome['status'] = p.read(p.RUN+'/CPU_score_result_v1.json')['status']
        p.verify_plan(plan)
    except BaseException as exc:
        outcome['errors'].append(dict(type=type(exc).__name__, message=str(exc)))
    outcome['owner_seconds'] = (time.monotonic_ns()-t['owner_start_ns'])/1e9
    outcome.update(automatic_retry=False, automatic_training=False, default_promotion=False)
    p.save(folder, 'actual_outcome_v1.json', outcome)
    print(json.dumps(outcome))
    return not outcome['errors']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.execute:
        sys.exit(0 if execute() else 1)
    else:
        receipt = p.read(p.PREP+'/CPU_preflight_result_v1.json')
        p.check(receipt['launch_plan_binding'])
        p.verify_plan(p.read(receipt['launch_plan_binding']['path']))
        print(json.dumps(dict(status='PASS_CPU_VALIDATE_ONLY', model_forwards=0, optimizer_updates=0)))
