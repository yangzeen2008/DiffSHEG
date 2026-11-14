"""One observational replay of existing case1, seed4321, without learning.

Reuse the unchanged accepted worker, owner and stage lifecycle in a new module
namespace. The only selected input change is the existing counterpart seed.
"""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import (bounded_json, file_binding, require, make_token, python_command,
    WindowsJob, Identity, await_release, supervise_stage, watchdog, output_sizes)
from utils.c010_pinned_output_scan_v2 import FastLiveResourceGuard
from utils import c010_ce64_e59_resume_v1 as R
from assets import run_c010_E64_shadow_trace_v1 as ORIGINAL

RUN = ORIGINAL.RUN
OUT = ROOT/'logs/c010_E64_existing_seed_contrast_CPU_20261027'
DEFAULT = OUT/'disabled_protocol_v1.json'
FLAGS = ORIGINAL.FLAGS
LIMITS = copy.deepcopy(ORIGINAL.LIMITS)
read = R.read
digest = R.digest


def build(path=DEFAULT):
    base = ORIGINAL.load()
    p = copy.deepcopy(base)
    original = read(RUN/'enabled_protocol_v1.json')
    worker = read(RUN/'actual_run/generation_result_v1.json')
    case = worker['branches']['E']['quality_cases'][1]
    case32 = original['E32_cases'][1]
    expected = dict(base['case']['identity'], seed=4321)
    require(case['index'] == case32['index'] == 1 and case['identity'] == case32['identity'] == expected,
            'Only original same-source counterpart, not a searched new seed')
    p.update(schema='c010_E64_existing_seed_contrast_protocol_v1', protocol_file=str(Path(path).resolve()),
             case=case, case32=case32, execution_enabled=False, execution_ready=False,
             contrast_identity=base['case']['identity'], contrast_origin='posthoc existing two-seed contrast, not confirmation',
             new_seeds=0, new_candidate=False, gain_selection=False)
    old = ROOT/'logs/c010_E64_shadow_observation_single_20261026T201329Z'
    more = [Path(__file__), old/'final_handoff_v1.json', old/'actual_run/generation_result_v1.json',
            old/'actual_run/trace_arrays_v1.npz',
            ROOT/'logs/c010_CE64_source_seed_joint_support_CPU_20261027/result_v1.json',
            ROOT/'logs/c010_CE64_source_seed_joint_support_CPU_20261027/seed_strata_v1.json']
    p['input_bindings'] += [file_binding(f) for f in more]
    for row in (case, case32):
        p['input_bindings'] += [row['arrays_binding'], row['component_manifest_binding']]
    p['input_bindings'] = list({b['path']: b for b in p['input_bindings']}.values())
    return p


def load(path=DEFAULT):
    p, expected = read(path), build(path)
    require(set(p) == set(expected) and all(p[k] == v for k, v in expected.items() if k not in FLAGS),
            'Only two explicit observation flags can differ from exact case1 plan')
    require(all(type(p[k]) is bool for k in FLAGS), 'Typed observation flags')
    return p


def sources(p):
    require(p == load(p['protocol_file']), 'Exact existing-seed observation protocol')
    for b in p['input_bindings']:
        require(file_binding(b['path']) == b, 'Unchanged bound source/input')


def admit(p, scope):
    require(all(p[k] is True for k in FLAGS), 'Observation disabled before model/scope release')
    require(file_binding(scope['path']) == scope and scope['bytes'] < 65536, 'New own bounded scope')
    a = read(scope['path'])
    require(a['schema'] == 'c010_E64_existing_seed_contrast_start_v1' and a['source'] == 'direct_user_message'
            and a['intent'] == 'one_existing_counterpart_seed_observational_replay' and a['user_instruction']
            and a['protocol_sha256'] == digest(p) and a['identity'] == p['case']['identity']
            and a['limits'] == LIMITS and a['fields'] == 1600 and a['shadow_head_calls'] == 800
            and a['AD'] == a['updates'] == a['labels'] == a['new_seeds'] == 0
            and a['allow_retry'] is a['allow_extension'] is False, 'One named observational replay only')


def journal_accounting(path):
    return dict(status='NO_FORWARD_COMPLETION_INFERRED_FROM_MISSING_WORKER_RETURN', automatic_retry=False)


# Exact accepted bodies, new globals; no original module globals/files patched.
C = SimpleNamespace(digest=digest, read=read, journal_accounting=journal_accounting)
def function(path, name):
    return copy.deepcopy(next(n for n in ast.parse(Path(path).read_text('utf8')).body
                              if isinstance(n, ast.FunctionDef) and n.name == name))


_owner_path = ROOT/'assets/run_c010_E32_quality_v2.py'
_worker_path = ROOT/'assets/run_c010_E64_shadow_trace_v1.py'
_stage_path = ROOT/'assets/run_c010_E32_stage_trace_v1.py'
_owned, _worker, _stage = function(_owner_path, 'owned'), function(_worker_path, 'worker'), function(_stage_path, 'stage')
_changed = 0
for _node in ast.walk(_stage):
    if isinstance(_node, ast.ImportFrom) and _node.module == 'utils.c010_E32_stage_observer_v1':
        _node.module = 'utils.c010_E64_shadow_observer_v1'
        _changed += 1
require(_changed == 1, 'Existing E64 CPU analysis import only')
for _node in (_owned, _worker, _stage):
    exec(compile(ast.fix_missing_locations(ast.Module(body=[_node], type_ignores=[])), '<accepted_body_new_case1_namespace>', 'exec'), globals())


def prepare():
    require(not OUT.exists(), 'Exclusive counterpart observation preparation')
    p = build()
    old = read(ROOT/'logs/c010_E64_shadow_observation_single_20261026T201329Z/final_handoff_v1.json')
    require(all(not Identity(**v).alive() for v in old['identities'].values()), 'Previous exact compute closed')
    require(all(not p[k] for k in FLAGS) and not p['training_authorized'], 'Default disabled; no learning')
    require(p['case']['identity']['seed'] == 4321 and p['contrast_identity']['seed'] == 1234,
            'Complete original seed pair, not new noise')
    require(ast.dump(function(_worker_path, 'worker'), include_attributes=False) == ast.dump(_worker, include_attributes=False),
            'Worker body unchanged')
    OUT.mkdir(exist_ok=False)
    bounded_json(DEFAULT, p)
    sources(load())
    receipt = dict(status='NEW_CASE1_BINDING_AND_UNCHANGED_EXECUTION_BODIES_VERIFIED',
                   case=p['case']['identity'], real_models=0, real_fields=0, AD=0, updates=0, labels=0,
                   old_lifecycle_and_observer_tests_repeated=False,
                   worker_AST_sha256=hashlib.sha256(ast.dump(_worker, include_attributes=False).encode()).hexdigest(),
                   owner_AST_sha256=hashlib.sha256(ast.dump(_owned, include_attributes=False).encode()).hexdigest(),
                   default_execution_enabled=False, scope_created=False,
                   bindings=[file_binding(Path(__file__)), file_binding(DEFAULT)])
    bounded_json(OUT/'CPU_case_route_v1.json', receipt)
    print(json.dumps(receipt, ensure_ascii=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ('prepare', 'run', 'worker', 'scorer', 'watchdog'):
        mode.add_argument('--'+name, action='store_true')
    for name in ('protocol', 'out', 'scope', 'token'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--token-sha')
    a = parser.parse_args()
    if a.prepare:
        prepare()
        return
    p = load(a.protocol or DEFAULT)
    require(all(p[k] is True for k in FLAGS), 'Default disabled before output or model')
    if a.run:
        scope = file_binding(a.scope)
        admit(p, scope)
        sources(p)
        bounded_json(a.scope.with_name(a.scope.name+'.used.json'), dict(scope=scope, protocol_sha256=digest(p), automatic_retry=False))
        token = owned(p, a.out, scope)
        root = Path(token['output_dir'])
        sources(p)
        g, r = read(root/'generation_result_v1.json'), read(root/'CPU_analysis_receipt_v1.json')
        require(g['failure'] is None and g['fields'] == 1600
                and g['shadow_head32_calls'] == g['same_hidden_checks'] == 800
                and g['arrays_equal_to_original'] == 34 and g['states_unchanged']
                and g['protocol_sha256'] == r['protocol_sha256'] == digest(p)
                and g['attempt_nonce'] == r['attempt_nonce'] == token['nonce'], 'Complete exact counterpart replay')
        total, logs = output_sizes(root)
        require(time.monotonic() < token['owner_deadline'] and total+(1 << 16) < LIMITS['output_bytes']
                and logs < LIMITS['log_bytes'], 'Original bounded publication')
        bounded_json(root/'completion_v1.json', dict(status='EXISTING_SEED4321_SHADOW_OBSERVATION_COMPLETE_NOT_QUALITY',
            identity=p['case']['identity'], fields=1600, shadow_head_calls=800, AD=0, updates=0,
            optimizer_instances=0, label_payload_reads=0, new_seeds=0, resources_closed=True,
            protocol_sha256=digest(p), attempt_nonce=token['nonce'], quality_evaluated=False,
            automatic_extension=False, queued_actions=[],
            bindings=[file_binding(root/n) for n in ('generation_result_v1.json', 'CPU_analysis_receipt_v1.json',
                                                   'stage_analysis_v1.json', 'lifecycle_v1.json')]))
        print('EXISTING_SEED4321_SHADOW_OBSERVATION_COMPLETE')
    elif a.worker or a.scorer:
        stage(p, a.token, a.token_sha, 'worker' if a.worker else 'scorer')
    else:
        t = read(a.token)
        admit(p, t['launch_scope'])
        require(t['protocol_sha256'] == digest(p), 'Own counterpart watchdog')
        bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json', watchdog(a.token, a.token_sha))


if __name__ == '__main__':
    main()
