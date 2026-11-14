"""E183 read-only evidence gate for raw QPC four-source GPU preflight.

Only metadata, source code and the already reviewed input-bank bytes are read.
No model/checkpoint/archive is read, no arrays are decoded and no process is
started. Even complete real evidence does not grant execution authority: a
future owned executor must recheck model material and monitor its full budget.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from assets import development_sampling_qpc_contract_v1 as qpc
from assets import development_sampling_final_outcome_v1 as outcome
SCHEMA = 'development_sampling_admission_request_v2'
EVIDENCE_SCHEMA = 'development_sampling_admission_evidence_v2'
REVIEW_SCHEMA = 'development_sampling_admission_independent_review_v2'
RAW_SCHEMA = 'development_sampling_admission_raw_capture_v2'
MAX_METADATA_BYTES = 1 << 20
TTL_SECONDS = 300
PROOF_ROOT = 'logs/e183_final_outcome_admission_20261011/current_gpu_proofs'
KINDS = ('target', 'owned_stop_wall', 'owned_stop_rss', 'source_cost')
PROOF_PATHS = {kind: PROOF_ROOT+'/'+kind+'.json' for kind in KINDS}
REVIEW_PATH = PROOF_ROOT+'/independent_review.json'
OUTCOME_PHASES = (*KINDS, 'independent_review')
PRODUCERS = dict(target='assets/probe_development_sampling_target_v7.py',
    owned_stop_wall='assets/probe_development_sampling_owned_stop_v7.py',
    owned_stop_rss='assets/probe_development_sampling_owned_stop_v7.py',
    source_cost='assets/probe_development_sampling_source_cost_v7.py',
    independent_review='assets/review_development_sampling_proofs_v7.py')
E176_FINAL = dict(path='logs/e176_development_sampling_preparation_20261011/sampling_preparation_final_receipt_v1.json',
    bytes=30280, sha256='ebbae6dc20cd9b494e13061db1367e2077837fcdd75d72c83ae13cf7bc708bdf')
PROTOCOL = dict(path='logs/e176_development_sampling_preparation_20261011/protocol_v2.json',
    bytes=36547, sha256='59700ff6bf84a8cf31618c6c8632047dac2b99af9495cf2ccaff389d5e26c297')
BANK = dict(path='bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/inputs.npz',
    bytes=16433451, sha256='8878e5760399a9fafd7120bc8409054acf8171f9fe45ae5e75267cfc42703b67')
CARD = dict(path='bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/data_card.json',
    bytes=201033, sha256='e52b719ff19a416d97af53565456f7553566c63d07a68ed6db16424cb15a5120')
RUNTIME = dict(path='assets/development_sampling_runtime_v1.py', bytes=23905,
    sha256='cb3aff030cbe60e53775e90da838c1d50b5abf146c743877c34ce2fe4708bc2e')
VERIFIER_REL = 'assets/development_sampling_admission_v7.py'
EXPECTED_ENCODER = '47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
EXPECTED_CHECKPOINT = '7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9'
CLIPS = ['1_wayne_0_114_114','2_scott_0_104_104','3_solomon_0_81_81','4_lawrence_0_87_87']
STOP_CAPS = dict(wall_seconds=2, rss_bytes=64 << 20, export_bytes=1 << 20,
    poll_seconds=0.01, cleanup_grace_seconds=2)
SOURCE_NAMES = ('assets/prepare_development_sampling_v1.py', 'assets/development_sampling_runtime_v1.py',
    'assets/development_sampling_quality_v1.py', 'tests/regression/development_sampling_contract_v1_checks.py',
    'tests/regression/development_sampling_runtime_v1_checks.py', 'tests/regression/development_sampling_quality_v1_checks.py',
    'assets/development_condition_bank_v1.py', 'assets/development_condition_bank_supervisor_v1.py',
    'utils/rollout_process_supervisor.py')
SCOPE = dict(execution_ready=False, real_backend_admitted=False, model_material_current_verified=False,
    gpu_entry_connected=False, full_sampling_completion_proven=False, training_authorized=False,
    optimizer_updates=0, sealed_holdout_read=False, default_promotion_authorized=False,
    automatic_retries=0, budget_extension=False, new_generated_quality_evaluated=False)


class AdmissionError(ValueError):
    pass


def require(value, message):
    if not value:
        raise AdmissionError(message)


def json_value(value, depth=0):
    """Reject bool-as-number, nonfinite and non-JSON injected structures."""
    require(depth <= 64, 'Bounded JSON nesting')
    kind = type(value)
    if value is None or kind in (str, bool):
        return
    if kind is int:
        require(len(str(abs(value))) <= 20, 'Bounded integer metadata')
    elif kind is float:
        require(math.isfinite(value), 'Finite metadata number')
    elif kind is list:
        for item in value:
            json_value(item, depth+1)
    elif kind is dict:
        require(all(type(k) is str for k in value), 'String JSON keys')
        for item in value.values():
            json_value(item, depth+1)
    else:
        raise AdmissionError('Strict JSON value required')


def exact(left, right):
    json_value(left); json_value(right)
    return json.dumps(left, sort_keys=True, separators=(',', ':'), allow_nan=False) == json.dumps(
        right, sort_keys=True, separators=(',', ':'), allow_nan=False)


def keys(value, expected, message):
    require(type(value) is dict and set(value) == set(expected), message)


def integer(value, low=0, high=None):
    require(type(value) is int and value >= low and (high is None or value <= high), 'Typed integer bound')
    return value


def number(value, low=0, high=None):
    require(type(value) in (int, float) and math.isfinite(value) and value >= low
        and (high is None or value <= high), 'Typed finite number bound')
    return value


def digest(value):
    require(type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None, 'SHA256 identity')
    return value


def strict_json(path, *, guard=None):
    if guard is not None:
        return guard.guarded_action('metadata-json-read:'+str(path),lambda:strict_json(path))
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= MAX_METADATA_BYTES,
        'Bounded regular metadata JSON')
    def pairs(rows):
        result = {}
        for key, value in rows:
            require(key not in result, 'Duplicate JSON key: '+key)
            result[key] = value
        return result
    def finite(raw):
        value = float(raw); number(value, low=-float('inf')); return value
    def bounded(raw):
        require(len(raw.lstrip('-')) <= 20, 'Bounded integer metadata'); return int(raw)
    try:
        value = json.loads(path.read_text(encoding='utf8'), object_pairs_hook=pairs,
            parse_float=finite, parse_int=bounded,
            parse_constant=lambda raw: (_ for _ in ()).throw(AdmissionError('Nonfinite JSON '+raw)))
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise AdmissionError('Invalid bounded JSON') from error
    json_value(value)
    return value


def confined(rel, root=ROOT):
    require(type(rel) is str and rel and '\\' not in rel and ':' not in rel,
        'Relative POSIX path required')
    part = Path(rel)
    require(not part.is_absolute() and '..' not in part.parts and part.as_posix() == rel,
        'Canonical confined path required')
    base = Path(root).resolve(); path = base / part
    require(path.resolve().is_relative_to(base) and not any(p.is_symlink() for p in [path, *path.parents]),
        'Symlink or path escape')
    return path


def binding(path, root=ROOT, *, guard=None):
    if guard is not None:
        return guard.guarded_action('metadata-file-hash:'+str(path),lambda:binding(path,root))
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Regular bound file required')
    before = path.stat(); hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(block)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'File changed while hashing')
    return dict(path=path.relative_to(Path(root)).as_posix(), bytes=after.st_size, sha256=hasher.hexdigest())


def binding_shape(value, *, expected_path=None, maximum=None):
    keys(value, ('path', 'bytes', 'sha256'), 'Exact file binding')
    confined(value['path']); integer(value['bytes'], 1, maximum); digest(value['sha256'])
    if expected_path is not None:
        require(value['path'] == expected_path, 'Fixed source/proof path required')


def verify_binding(value, root=ROOT, *, maximum=None, guard=None):
    binding_shape(value, maximum=maximum)
    path=confined(value['path'],root)
    require(path.is_file() and path.stat().st_size == value['bytes'], 'Bound file size differs: '+value['path'])
    require(binding(path, root,guard=guard) == value, 'Binding changed: '+value['path'])


def metadata_binding(rel, root=ROOT, *, guard=None):
    path=confined(rel,root)
    require(path.is_file() and 0 < path.stat().st_size <= MAX_METADATA_BYTES, 'Bounded proof metadata before hashing')
    return binding(path,root,guard=guard)


def utc_epoch(value):
    require(type(value) is str and re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z', value) is not None,
        'Canonical UTC timestamp')
    try:
        return datetime.strptime(value, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc).timestamp()
    except ValueError as error:
        raise AdmissionError('Invalid UTC timestamp') from error


def fresh(record, now_epoch):
    number(now_epoch, 1)
    issued, expires = utc_epoch(record['issued_utc']), utc_epoch(record['expires_utc'])
    require(0 < expires-issued <= TTL_SECONDS and issued <= now_epoch < expires,
        'Expired, future or excessive-lifetime evidence')
    return issued, expires


def load_context(root=ROOT, *, guard=None):
    """Hash fixed safe files; compare statically frozen runtime metadata."""
    verify_binding(E176_FINAL, root,guard=guard)
    final = strict_json(confined(E176_FINAL['path'], root),guard=guard)
    require(final['status'] == 'COMPLETE_CPU_SAMPLING_CRITERIA_AND_ADAPTER_GPU_NOT_ADMITTED'
        and exact(final['protocol'], PROTOCOL), 'Exact E176 final context')
    verify_binding(PROTOCOL, root,guard=guard)
    protocol = strict_json(confined(PROTOCOL['path'], root),guard=guard)
    require(protocol['schema'] == 'development_sampling_preparation_v1' and protocol['experiment'] == 'E-176'
        and protocol['execution_ready'] is False, 'Frozen E176 CPU-only protocol')
    require(set(protocol['source_bindings']) == set(SOURCE_NAMES)
        and exact(protocol['source_bindings'], final['source_bindings']), 'E176 exact nine-source set')
    for rel, item in protocol['source_bindings'].items():
        binding_shape(item, expected_path=rel); verify_binding(item, root, maximum=1 << 20,guard=guard)
    require(exact(protocol['source_bindings'][RUNTIME['path']], RUNTIME), 'Frozen runtime identity')
    require(exact(protocol['inputs']['bank'], BANK) and exact(protocol['inputs']['data_card'], CARD), 'Fixed bank/card')
    verify_binding(BANK, root,guard=guard); verify_binding(CARD, root, maximum=MAX_METADATA_BYTES,guard=guard)
    card = strict_json(confined(CARD['path'], root),guard=guard)
    require(exact(protocol['clips'], card['clips']) and [r['clip'] for r in card['clips']] == CLIPS,
        'Fixed ordered four-source nominations')
    # The frozen runtime source is hashed above. No project module is imported
    # or executed: its full scalar metadata is statically copied in this gate.
    expected=fixture_context()
    for key in ('spec','resource_caps','mode_counts'):
        require(exact(protocol[key],expected[key]), 'Frozen runtime metadata differs: '+key)
    verify_binding(RUNTIME, root,guard=guard)
    verify_binding(PROTOCOL, root,guard=guard); verify_binding(E176_FINAL, root,guard=guard); verify_binding(BANK, root,guard=guard)
    return dict(e176_final=copy.deepcopy(E176_FINAL), protocol=copy.deepcopy(PROTOCOL),
        input_bank=copy.deepcopy(BANK), data_card=copy.deepcopy(CARD), clips=copy.deepcopy(protocol['clips']),
        source_bindings=copy.deepcopy(protocol['source_bindings']), spec=copy.deepcopy(expected['spec']),
        resource_caps=copy.deepcopy(expected['resource_caps']), mode_counts=copy.deepcopy(expected['mode_counts']))


def make_request(root=ROOT, *, guard=None):
    context = load_context(root,guard=guard)
    return dict(schema=SCHEMA, experiment='E-183', context=context,
        verifier_binding=binding(confined(VERIFIER_REL, root), root,guard=guard),
        proof_paths=copy.deepcopy(PROOF_PATHS), review_path=REVIEW_PATH,
        producer_paths=copy.deepcopy(PRODUCERS), ttl_seconds=TTL_SECONDS,
        stop_caps=copy.deepcopy(STOP_CAPS), scope=copy.deepcopy(SCOPE))


def context_shape(context):
    keys(context, ('e176_final','protocol','input_bank','data_card','clips','source_bindings','spec','resource_caps','mode_counts'),
        'Exact context metadata')
    for key, expected in [('e176_final',E176_FINAL),('protocol',PROTOCOL),('input_bank',BANK),('data_card',CARD)]:
        require(exact(context[key], expected), 'Frozen context binding: '+key)
    sources = context['source_bindings']
    require(type(sources) is dict and set(sources) == set(SOURCE_NAMES), 'Exact frozen source identities')
    for rel, item in sources.items():
        binding_shape(item, expected_path=rel, maximum=1 << 20)
    require(exact(sources[RUNTIME['path']], RUNTIME), 'Frozen runtime binding')
    require(type(context['clips']) is list and len(context['clips']) == 4 and all(type(row) is dict for row in context['clips'])
        and [row.get('clip') for row in context['clips']] == CLIPS, 'Ordered four nominations')
    expected = fixture_context()
    for key in ('spec','resource_caps','mode_counts'):
        require(exact(context[key],expected[key]), 'Exact frozen sampling '+key)


def validate_request(value, *, root=ROOT, guard=None):
    value = strict_json(value,guard=guard) if not isinstance(value, dict) else value
    json_value(value)
    keys(value, ('schema','experiment','context','verifier_binding','proof_paths','review_path','producer_paths',
        'ttl_seconds','stop_caps','scope'), 'Exact admission request')
    require(value['schema'] == SCHEMA and value['experiment'] == 'E-183', 'Admission request schema')
    require(exact(value['proof_paths'],PROOF_PATHS) and value['review_path'] == REVIEW_PATH
        and exact(value['producer_paths'],PRODUCERS), 'Fixed real proof namespace and producers')
    require(type(value['ttl_seconds']) is int and value['ttl_seconds'] == TTL_SECONDS
        and exact(value['stop_caps'],STOP_CAPS) and exact(value['scope'],SCOPE), 'Fixed typed admission scope')
    context_shape(value['context'])
    require(exact(value['context'], load_context(root,guard=guard)), 'Current frozen context and request differ')
    binding_shape(value['verifier_binding'], expected_path=VERIFIER_REL, maximum=1 << 20)
    verify_binding(value['verifier_binding'],root,maximum=1 << 20,guard=guard)
    return value


def identity_shape(identity, context):
    keys(identity, ('host_id','boot_id','session_id','gpu_uuid','device_index','gpu_name','software',
        'deterministic_flags','model_sha256','checkpoint_sha256','input_bank','data_card','clips','protocol','source_bindings'),
        'Exact target/software/material identity')
    digest(identity['host_id']); digest(identity['checkpoint_sha256'])
    require(identity['checkpoint_sha256'] == EXPECTED_CHECKPOINT, 'Historical E9 checkpoint identity metadata')
    for key in ('boot_id','session_id'):
        require(type(identity[key]) is str and re.fullmatch('[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',identity[key]) is not None,
            'Canonical boot/session UUID')
    require(type(identity['gpu_uuid']) is str and re.fullmatch('GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',identity['gpu_uuid']) is not None,
        'Physical GPU UUID required')
    integer(identity['device_index'],0,63)
    require(type(identity['gpu_name']) is str and 0 < len(identity['gpu_name']) <= 128, 'GPU model identity')
    keys(identity['software'], ('python','torch','cuda','cudnn','driver'), 'Exact software versions')
    require(all(type(v) is str and 0 < len(v) <= 128 for v in identity['software'].values()), 'Concrete software versions')
    require(exact(identity['deterministic_flags'],dict(deterministic_algorithms=True,cudnn_deterministic=True,
        cudnn_benchmark=False,allow_tf32=False,training=False,grad_enabled=False)), 'FP32 deterministic evaluation flags')
    require(identity['model_sha256'] == EXPECTED_ENCODER, 'Historical E9 encoder identity metadata')
    for key in ('input_bank','data_card','clips','protocol','source_bindings'):
        require(exact(identity[key],context[key]), 'Source/target context join: '+key)


def pid_identity(value):
    keys(value, ('pid','create_time'), 'Exact process identity')
    integer(value['pid'],1); number(value['create_time'],1)
    return value['pid'],value['create_time']


def raw_descriptor(value):
    try:
        return qpc.validate_descriptor(value)
    except qpc.QPCContractError as error:
        raise AdmissionError(str(error)) from error


def raw_sample(descriptor, sample):
    try:
        return qpc.require_domain(descriptor, sample)
    except qpc.QPCContractError as error:
        raise AdmissionError(str(error)) from error


def timing_values(receipt):
    try:
        return qpc.timing_values(receipt['clock_descriptor'], receipt['execution_stop_sample'],
            receipt['cleanup_descriptor'], receipt['cleanup_end_sample'])
    except qpc.QPCContractError as error:
        raise AdmissionError(str(error)) from error


def native_receipt_shape(value, descriptor, sample=None):
    """Validate original six returned API facts, with no native call or inference."""
    require(type(value) is dict and set(value) in ({'status','calls'}, {'status','calls','loader'}),
        'Closed native clock receipt')
    require(value['status'] == 'NATIVE_SAMPLE_VALIDATED', 'Native sample must have returned and validated')
    if 'loader' in value:
        require(value['loader'] == 'LOADED', 'Native loader returned fact required')
    calls = value['calls']
    names = ('identity_before','frequency_before','counter_before_validation','frequency_after',
        'identity_after','counter_after_validation')
    require(type(calls) is list and len(calls) == 6, 'Exactly six native API facts required')
    for row, name in zip(calls, names):
        keys(row, ('api','status','value'), 'Exact native API returned fact')
        require(row['api'] == name and row['status'] == 'RETURNED', 'Native API order and return required')
    identity = [descriptor['host_id'],descriptor['boot_id']]
    require(exact(calls[0]['value'], identity) and exact(calls[4]['value'], identity),
        'Native before/after host and boot facts differ')
    for row in (calls[1], calls[3]):
        integer(row['value'],1,qpc.MAX_TICK)
        require(row['value'] == descriptor['frequency_hz'], 'Native before/after frequency facts differ')
    before = integer(calls[2]['value'],0,qpc.MAX_TICK)
    after = integer(calls[5]['value'],before,qpc.MAX_TICK)
    require(after >= descriptor['owner_start_tick'], 'Native sample before original owner start')
    if sample is not None:
        require(raw_sample(descriptor,sample) == after, 'Final native counter must attest exact raw sample')
    return after


def native_receipts_shape(values, descriptor, *, required_samples=()):
    require(type(values) is list and 1 <= len(values) <= 64, 'Bounded retained original native sample receipts required')
    ticks = [native_receipt_shape(row,descriptor) for row in values]
    require(all(left <= right for left,right in zip(ticks,ticks[1:])), 'Native sample ledger counter regressed')
    for sample in required_samples:
        require(raw_sample(descriptor,sample) in ticks, 'Raw sample lacks its original native API facts')
    return ticks


def sampling_shape(obs, receipt):
    descriptor = receipt['clock_descriptor']
    start = raw_sample(descriptor,obs['sampling_start_sample'])
    end = raw_sample(descriptor,obs['sampling_end_sample'])
    require(descriptor['owner_start_tick'] <= start < end <= receipt['execution_stop_sample']['tick'],
        'Synchronized sample endpoints within original execution interval')
    ticks = integer(obs['sampling_ticks'],1,qpc.MAX_TICK)
    require(ticks == end-start, 'Sampling raw tick subtraction differs')
    display = obs['sampling_seconds_display']
    require(type(display) is float and math.isfinite(display) and display == ticks/descriptor['frequency_hz'],
        'Sampling seconds are derived display only')
    require(type(obs['native_clock_receipts']) is list and len(obs['native_clock_receipts']) == 2,
        'Exact two synchronized endpoint native receipts')
    native_receipt_shape(obs['native_clock_receipts'][0],descriptor,obs['sampling_start_sample'])
    native_receipt_shape(obs['native_clock_receipts'][1],descriptor,obs['sampling_end_sample'])


def owned_shape(receipt, *, completed, stop_reason, caps, issued_epoch):
    keys(receipt, ('nonce','owner','worker','owned_identities','platform','native_containment',
        'native_owned_members_after_cleanup','cleanup_verified','remaining_running','remaining_zombie','cleanup_errors',
        'completed','worker_returncode','stop_reason','resource_caps',
        'observed_worker_tree_peak_rss_bytes','aggregate_encoded_bytes','automatic_retries','budget_extension',
        'clock_descriptor','execution_stop_sample','cleanup_descriptor','cleanup_end_sample',
        'execution_elapsed_ticks','cleanup_elapsed_ticks','elapsed_ticks','native_clock_verified',
        'native_member_observations','clock_failure','native_clock_receipts','original_popen_cleanup',
        'native_sample_count','native_attestation_scope'),
        'Exact owned supervisor receipt')
    require(type(receipt['nonce']) is str and re.fullmatch('[0-9a-f]{32}',receipt['nonce']) is not None, 'Owned nonce')
    owner, worker = pid_identity(receipt['owner']), pid_identity(receipt['worker'])
    require(type(receipt['owned_identities']) is list and receipt['owned_identities'], 'Owned PID/create-time ledger')
    identities = [pid_identity(row) for row in receipt['owned_identities']]
    require(len(set(identities)) == len(identities) and len({r[0] for r in identities}) == len(identities)
        and worker in identities and owner[0] not in {r[0] for r in identities}, 'Unique owned descendant identity; owner outside')
    require((receipt['platform'],receipt['native_containment']) == ('windows','WINDOWS_JOB'),
        'Raw QPC admission requires native Windows owned containment')
    integer(receipt['native_owned_members_after_cleanup'],0,0)
    require(receipt['cleanup_verified'] is True and receipt['completed'] is completed
        and receipt['stop_reason'] == stop_reason and receipt['automatic_retries'] == 0
        and type(receipt['automatic_retries']) is int and receipt['budget_extension'] is False, 'Owned terminal outcome')
    for key in ('remaining_running','remaining_zombie','cleanup_errors'):
        require(type(receipt[key]) is list and not receipt[key], 'Empty owned cleanup '+key)
    if completed:
        integer(receipt['worker_returncode'],0,0)
    else:
        require(receipt['worker_returncode'] is None or type(receipt['worker_returncode']) is int
            and receipt['worker_returncode'] != 0, 'Stopped worker cannot report normal successful return')
    descriptor=raw_descriptor(receipt['clock_descriptor'])
    require(descriptor['owner_nonce'] == receipt['nonce'] and descriptor['owner_pid'] == owner[0]
        and type(owner[1]) is float and descriptor['owner_create_time'] == owner[1]
        and descriptor['wall_seconds'] == caps['wall_seconds'], 'Original descriptor owner/nonce/birth/cap join')
    require(receipt['native_clock_verified'] is True and receipt['clock_failure'] is None,
        'Unknown or failed native clock cannot establish admission timing')
    timings=timing_values(receipt)
    for key,value in timings.items():
        integer(receipt[key],0,qpc.MAX_TICK)
        require(receipt[key] == value, 'Exact execution/cleanup/total tick join: '+key)
    start={key:descriptor[key] for key in ('backend','host_id','boot_id','frequency_hz')}
    start['tick']=descriptor['owner_start_tick']
    samples=[start,receipt['execution_stop_sample'],receipt['cleanup_end_sample']]
    observations=receipt['native_member_observations']
    require(type(observations) is list and len(observations) == len(identities), 'Every native member retains metadata')
    observed=[]
    for row in observations:
        keys(row, ('pid','create_time','exe','ppid','first_observed_sample','ownership'), 'Exact first native member observation')
        observed.append(pid_identity({key:row[key] for key in ('pid','create_time')}))
        require(type(row['exe']) is str and 0 < len(row['exe']) <= 32768
            and Path(row['exe']).is_absolute(), 'Concrete absolute native member executable')
        integer(row['ppid'],1)
        require(row['ownership'] == 'WINDOWS_JOB' and row['ppid'] in {owner[0],*(item[0] for item in identities)},
            'Native member first ownership and parent ledger required')
        tick=raw_sample(descriptor,row['first_observed_sample'])
        require(tick <= receipt['cleanup_end_sample']['tick'], 'First ownership observation outside cleanup')
        samples.append(row['first_observed_sample'])
    require(len(set(observed)) == len(observed) and set(observed) == set(identities), 'Complete exact native member identity join')
    parents={row['pid']:row['ppid'] for row in observations}
    births={pid:created for pid,created in identities}; births[owner[0]]=owner[1]
    for row in observations:
        require(births[row['ppid']] <= row['create_time'], 'Observed native parent must predate child birth')
        current=row['pid']; seen=set()
        while current != owner[0]:
            require(current not in seen and current in parents, 'Native member ancestry must reach original owner without cycles')
            seen.add(current); current=parents[current]
    native_ticks=native_receipts_shape(receipt['native_clock_receipts'],descriptor,required_samples=samples)
    integer(receipt['native_sample_count'],len(native_ticks),qpc.MAX_TICK)
    require(receipt['native_attestation_scope'] == 'CRITICAL_ENDPOINTS_AND_FIRST_OWNERSHIP',
        'Explicit limited raw API export scope required')
    require(native_ticks[0] == descriptor['owner_start_tick']
        and native_ticks[-1] == receipt['cleanup_end_sample']['tick'], 'Critical raw ledger begins at original start and ends at cleanup')
    popen=receipt['original_popen_cleanup']
    keys(popen, ('entered','returned','verified','errors'), 'Exact original Popen handle cleanup facts')
    require(type(popen['entered']) is bool and type(popen['returned']) is bool and popen['verified'] is True
        and popen['entered'] is popen['returned'] and type(popen['errors']) is list and not popen['errors'],
        'Original born Popen handle must be inactive; emergency cleanup must return')
    # UTC metadata has one-second resolution. This is an internal ledger/time
    # join, not a process liveness check or a numerical quality tolerance.
    display_elapsed=timings['elapsed_ticks']/descriptor['frequency_hz']
    require(all(issued_epoch-display_elapsed-2 <= created <= issued_epoch+1 for _,created in identities),
        'Owned worker identities must be fresh for their observed job')
    require(owner[1] <= min(created for _,created in identities), 'Owner must predate its owned descendants')
    require(exact(receipt['resource_caps'],caps), 'Bounded supervisor resource limits')
    integer(receipt['observed_worker_tree_peak_rss_bytes'],1)
    integer(receipt['aggregate_encoded_bytes'],0,caps['export_bytes'] if 'export_bytes' in caps else caps['raw_export_bytes'])


def validate_evidence_bundle(bundle, context, *, now_epoch):
    """Pure structural/semantic validation; synthetic positive controls grant nothing."""
    json_value(bundle); json_value(context); context_shape(context); number(now_epoch,1)
    keys(bundle, ('schema','fixture_only','context_nonce','proofs','independent_review'), 'Exact evidence bundle')
    require(bundle['schema'] == EVIDENCE_SCHEMA and type(bundle['fixture_only']) is bool, 'Evidence schema/typed fixture marker')
    require(type(bundle['context_nonce']) is str and re.fullmatch('[0-9a-f]{32}',bundle['context_nonce']) is not None,
        'Bound context nonce')
    keys(bundle['proofs'],KINDS,'Four distinct current proof kinds')
    identity=None; target_window=None; nonces=set(); workers=set(); producer_bindings={}
    for kind in KINDS:
        record=bundle['proofs'][kind]
        keys(record, ('schema','kind','fixture_only','context_nonce','issued_utc','expires_utc','identity',
            'producer','supervisor','observations','raw_capture'), 'Exact '+kind+' evidence')
        require(record['schema'] == EVIDENCE_SCHEMA and record['kind'] == kind
            and record['fixture_only'] is bundle['fixture_only'] and record['context_nonce'] == bundle['context_nonce'],
            'Bound proof kind/fixture/nonce')
        window=fresh(record,now_epoch); identity_shape(record['identity'],context)
        if identity is None:
            identity=record['identity']; target_window=window
        else:
            require(exact(identity,record['identity']), 'Same host/device/software/material identity')
            require(target_window[0] <= window[0] and window[1] <= target_window[1], 'Proof inside target freshness window')
        binding_shape(record['producer'], expected_path=PRODUCERS[kind], maximum=1 << 20)
        binding_shape(record['raw_capture'], expected_path=PROOF_ROOT+'/'+kind+'_capture.json',maximum=MAX_METADATA_BYTES)
        producer_bindings[kind]=record['producer']
        receipt=record['supervisor']; obs=record['observations']
        if kind in ('owned_stop_wall','owned_stop_rss'):
            reason='WALL_DEADLINE' if kind == 'owned_stop_wall' else 'OWNED_RSS_LIMIT'
            owned_shape(receipt,completed=False,stop_reason=reason,caps=STOP_CAPS,issued_epoch=window[0])
            keys(obs, ('cpu_only','model_calls','cuda_calls','arrays_decoded','trigger_observed'), 'Exact CPU stop observations')
            require(obs['cpu_only'] is True and obs['arrays_decoded'] is False and obs['trigger_observed'] is True,
                'Actual CPU-only observed stop trigger')
            integer(obs['model_calls'],0,0); integer(obs['cuda_calls'],0,0)
            frequency=receipt['clock_descriptor']['frequency_hz']
            require(100*receipt['elapsed_ticks'] <= 401*frequency,
                'Original total stop bound [0,4.010] seconds')
            integer(receipt['observed_worker_tree_peak_rss_bytes'],1,context['resource_caps']['host_rss_bytes'])
            if kind == 'owned_stop_wall':
                require(receipt['execution_elapsed_ticks'] >= 2*frequency
                    and 100*receipt['execution_elapsed_ticks'] <= 201*frequency,
                    'Actual decision tick outside original [2.000,2.010] seconds')
                require(receipt['observed_worker_tree_peak_rss_bytes'] <= STOP_CAPS['rss_bytes'], 'Wall proof cannot be RSS stop')
            else:
                require(receipt['observed_worker_tree_peak_rss_bytes'] > STOP_CAPS['rss_bytes'], 'Owned RSS trigger observed')
                require(receipt['execution_elapsed_ticks'] < 2*frequency, 'RSS triggered before original wall deadline')
        elif kind == 'target':
            target_caps=dict(wall_seconds=60,rss_bytes=1 << 30,export_bytes=1 << 20)
            owned_shape(receipt,completed=True,stop_reason=None,caps=target_caps,issued_epoch=window[0])
            require(receipt['cleanup_end_sample']['tick'] < receipt['clock_descriptor']['owner_deadline_tick']
                and receipt['observed_worker_tree_peak_rss_bytes'] <= target_caps['rss_bytes'], 'Target probe within inclusive caps')
            keys(obs, ('actual_device_query','model_calls','checkpoint_read','archive_read'), 'Exact target observations')
            require(obs['actual_device_query'] is True and obs['checkpoint_read'] is False and obs['archive_read'] is False,
                'Target query excludes model material')
            integer(obs['model_calls'],0,0)
        else:
            caps=copy.deepcopy(context['resource_caps']); caps['field_calls']=200
            owned_shape(receipt,completed=True,stop_reason=None,caps=caps,issued_epoch=window[0])
            require(receipt['cleanup_end_sample']['tick'] < receipt['clock_descriptor']['owner_deadline_tick']
                and receipt['observed_worker_tree_peak_rss_bytes'] <= caps['host_rss_bytes'], 'Cold source probe within inclusive caps')
            expected=dict(solver='rk4',precision='float32',batch_size=4,clips=list(CLIPS),window_index=0,seed=144123,
                steps=50,shape=[4,34,192],cold_first=True,prefix=None,gt_prefix=False,own_history=False,warmup_calls=0,
                actual_field_calls=200,field_call_indices=list(range(1,201)),optimizer_updates=0,optimizer_present=False,
                gradients_present=False,model_training=False,sealed_holdout_read=False,postprocessing=False,
                finite_output=True,output_dtype='float32',output_shape=[4,34,192],model_hash_before=EXPECTED_ENCODER,
                model_hash_after=EXPECTED_ENCODER,material_rechecked_by_worker=True)
            keys(obs, tuple(expected)+('sampling_start_sample','sampling_end_sample','sampling_ticks',
                'sampling_seconds_display','native_clock_receipts','cuda_allocated_peak_bytes','cuda_reserved_peak_bytes'),
                'Exact source cold-cost observations')
            require(exact({k:obs[k] for k in expected},expected), 'New-source cold original batch4 RK4/50 fixed semantics and 200 actual calls')
            sampling_shape(obs,receipt)
            integer(obs['cuda_allocated_peak_bytes'],1,caps['cuda_allocated_bytes'])
            integer(obs['cuda_reserved_peak_bytes'],obs['cuda_allocated_peak_bytes'])
        require(receipt['clock_descriptor']['host_id'] == record['identity']['host_id']
            and receipt['clock_descriptor']['boot_id'] == record['identity']['boot_id'],
            'Raw clock domain joins actual target host and boot')
        if producer_bindings:
            first=bundle['proofs']['target']['supervisor']['clock_descriptor']
            require(all(receipt['clock_descriptor'][key] == first[key]
                for key in ('backend','host_id','boot_id','frequency_hz')), 'All proof jobs share current raw QPC domain')
        require(receipt['nonce'] not in nonces and pid_identity(receipt['worker']) not in workers,
            'Separate independently owned proof jobs')
        nonces.add(receipt['nonce']); workers.add(pid_identity(receipt['worker']))
    review=bundle['independent_review']
    keys(review, ('schema','status','fixture_only','context_nonce','issued_utc','expires_utc','identity','producer',
        'reviewer_id','reviewer_process','reviewed_proof_bindings','reviewed_capture_bindings','reviewed_producer_bindings',
        'issues','independent'), 'Exact independent evidence review')
    require(review['schema'] == REVIEW_SCHEMA and review['status'] == 'PASS_CURRENT_TARGET_STOP_AND_SOURCE_COST'
        and review['fixture_only'] is bundle['fixture_only'] and review['context_nonce'] == bundle['context_nonce']
        and review['independent'] is True and type(review['issues']) is list and not review['issues'], 'Independent review PASS')
    require(type(review['reviewer_id']) is str and 0 < len(review['reviewer_id']) <= 128, 'Named independent reviewer')
    reviewer=pid_identity(review['reviewer_process'])
    occupied={r['supervisor']['owner']['pid'] for r in bundle['proofs'].values()}
    occupied.update(row['pid'] for r in bundle['proofs'].values() for row in r['supervisor']['owned_identities'])
    require(reviewer[0] not in occupied,
        'Reviewer distinct from producers and owners')
    window=fresh(review,now_epoch)
    require(window[0]-TTL_SECONDS <= reviewer[1] <= window[0]+1, 'Fresh independent reviewer process metadata')
    require(target_window[0] <= window[0] and window[1] <= target_window[1]
        and exact(review['identity'],identity), 'Same fresh reviewed identity')
    require(window[0] >= max(utc_epoch(r['issued_utc']) for r in bundle['proofs'].values()), 'Review follows all proof observations')
    binding_shape(review['producer'],expected_path=PRODUCERS['independent_review'],maximum=1 << 20)
    for label in ('reviewed_proof_bindings','reviewed_capture_bindings','reviewed_producer_bindings'):
        keys(review[label],KINDS,'Exact reviewed binding set')
        for kind,item in review[label].items():
            path=PROOF_PATHS[kind] if label=='reviewed_proof_bindings' else (
                PROOF_ROOT+'/'+kind+'_capture.json' if label=='reviewed_capture_bindings' else PRODUCERS[kind])
            binding_shape(item,expected_path=path,maximum=MAX_METADATA_BYTES)
    require(exact(review['reviewed_capture_bindings'],{k:bundle['proofs'][k]['raw_capture'] for k in KINDS})
        and exact(review['reviewed_producer_bindings'],producer_bindings), 'Review raw-capture and current-producer bindings')
    return dict(status='STRUCTURAL_VALIDATION_ONLY', evidence_gate_passed=False,
        validated_proof_kinds=list(KINDS), cold_probe_field_calls=200,
        full_reference_field_calls=6600, full_timing_field_calls=8500, **copy.deepcopy(SCOPE))


def _observe_inherited_guard():
    """Bind the live inherited administrative owner before any evidence I/O."""
    required=('DIFFSHEG_OWNER_NONCE','DIFFSHEG_OWNER_PID','DIFFSHEG_OWNER_CREATE_TIME',
        'DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON','DIFFSHEG_OWNER_CAPS_JSON','DIFFSHEG_OWNER_OUTPUT_DIR',
        'DIFFSHEG_OWNER_WORKER_START_EPOCH','DIFFSHEG_OWNER_WALL_SECONDS')
    require(all(type(os.environ.get(key)) is str and os.environ[key] for key in required)
        and 'DIFFSHEG_OWNER_STARTED_MONOTONIC' not in os.environ, 'Fresh raw QPC administrative ownership required')
    from assets import probe_development_sampling_owned_stop_v7 as owned
    caps=owned._strict_environment_json(os.environ['DIFFSHEG_OWNER_CAPS_JSON'])
    descriptor=owned._strict_environment_json(os.environ['DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON'])
    raw_descriptor(descriptor)
    output=Path(os.environ['DIFFSHEG_OWNER_OUTPUT_DIR'])
    clock=qpc.clock_module()
    native=clock.NativeQPC()
    custody=owned.observe_worker_context(output,caps,sample_reader=native.sample)
    require(exact(custody['clock_descriptor'],descriptor), 'Inherited metadata owner descriptor changed')
    return clock.Guard(descriptor,sample_reader=native.sample,
        owned_stop_reader=lambda:owned.read_owned_stop(output/'stop_requested.json',descriptor))


def verify_outcomes(phases, *, root=ROOT, guard=None):
    """Require authoritative final seals before canonical evidence is read."""
    if guard is not None: guard.check('outcome-authority:entry')
    result = outcome.verify_required(phases, root=root, guard=guard)
    keys(result, phases, 'Exact authoritative outcome phase set')
    for item in result.values():
        keys(item, ('binding', 'seal'), 'Stable authoritative seal and byte binding')
    if guard is not None: guard.check('outcome-authority:return')
    return result


def recheck_outcomes(original, phases, *, root=ROOT, guard=None):
    require(exact(original, verify_outcomes(phases, root=root, guard=guard)),
        'Authoritative final outcomes changed during evidence verification')
    return original


def verify_admission(request=None, *, root=ROOT, guard=None):
    """Production namespace only; real clock cannot be supplied by a caller."""
    guard=_observe_inherited_guard() if guard is None else guard
    guard.check('admission:entry')
    authority = verify_outcomes(OUTCOME_PHASES, root=root, guard=guard)
    before = make_request(root,guard=guard) if request is None else validate_request(request,root=root,guard=guard)
    missing=[path for path in [*PROOF_PATHS.values(),REVIEW_PATH] if not guard.guarded_action(
        'admission:proof-existence:'+path,lambda rel=path:confined(rel,root).is_file())]
    if missing:
        require(exact(before,validate_request(before,root=root,guard=guard)), 'Context changed during missing-proof verification')
        recheck_outcomes(authority, OUTCOME_PHASES, root=root, guard=guard)
        guard.check('admission:missing-proof-return')
        return dict(status='NOT_ADMITTED',reason='MISSING_CURRENT_PROOFS',missing_paths=missing,
            evidence_gate_implemented=True,evidence_gate_passed=False,proof_producers_implemented=False,
            model_calls=0,cuda_calls=0,process_launches=0,arrays_decoded=False,**copy.deepcopy(SCOPE))
    now_epoch=time.time()
    proof_bindings={kind:metadata_binding(path,root,guard=guard) for kind,path in PROOF_PATHS.items()}
    review_binding=metadata_binding(REVIEW_PATH,root,guard=guard)
    records={kind:strict_json(confined(path,root),guard=guard) for kind,path in PROOF_PATHS.items()}
    review=strict_json(confined(REVIEW_PATH,root),guard=guard)
    for kind, record in records.items():
        guard.guarded_action('admission:outer-child-join:'+kind, lambda label=kind, value=record:
            outcome.match_record(label, value, authority[label]))
    guard.guarded_action('admission:review-outer-child-join', lambda:
        outcome.match_record('independent_review', review, authority['independent_review']))
    for item in [*proof_bindings.values(),review_binding]:
        verify_binding(item,root,maximum=MAX_METADATA_BYTES,guard=guard)
    bundle=dict(schema=EVIDENCE_SCHEMA,fixture_only=False,
        context_nonce=records['target'].get('context_nonce'),proofs=records,independent_review=review)
    guard.guarded_action('admission:pure-evidence-validation',lambda:
        validate_evidence_bundle(bundle,before['context'],now_epoch=now_epoch))
    require(all(record['fixture_only'] is False for record in records.values()) and review['fixture_only'] is False,
        'Production cannot admit synthetic or historical evidence')
    require(exact(review['reviewed_proof_bindings'],proof_bindings), 'Independent review exact raw proof file bindings')
    # Only JSON captures and producer code are hashed. Model/archive identities
    # remain inherited/reviewed metadata pending a future loader material check.
    bound=[*proof_bindings.values(),review_binding]
    for record in records.values():
        for item in (record['producer'],record['raw_capture']):
            verify_binding(item,root,maximum=MAX_METADATA_BYTES,guard=guard); bound.append(item)
        capture = strict_json(confined(record['raw_capture']['path'],root),guard=guard)
        expected_capture = {key:value for key,value in record.items() if key != 'raw_capture'}
        expected_capture['schema']=RAW_SCHEMA
        require(exact(capture,expected_capture), 'Raw capture/report owned identity and observations differ')
    verify_binding(review['producer'],root,maximum=MAX_METADATA_BYTES,guard=guard); bound.append(review['producer'])
    require(exact(before,validate_request(before,root=root,guard=guard)), 'Context/source files changed during evidence verification')
    for item in bound:
        verify_binding(item,root,maximum=MAX_METADATA_BYTES,guard=guard)
    require(exact({kind:strict_json(confined(path,root),guard=guard) for kind,path in PROOF_PATHS.items()},records)
        and exact(strict_json(confined(REVIEW_PATH,root),guard=guard),review), 'Proof/review metadata changed during verification')
    for item in [*proof_bindings.values(),review_binding]:
        verify_binding(item,root,maximum=MAX_METADATA_BYTES,guard=guard)
    guard.guarded_action('admission:final-fresh-evidence-validation',lambda:
        validate_evidence_bundle(bundle,before['context'],now_epoch=time.time()))
    recheck_outcomes(authority, OUTCOME_PHASES, root=root, guard=guard)
    guard.check('admission:verified-return')
    return dict(status='EVIDENCE_ADMITTED_MATERIAL_RECHECK_AND_EXECUTOR_PENDING',reason='EXECUTOR_AND_MATERIAL_RECHECK_PENDING',
        evidence_gate_implemented=True,evidence_gate_passed=True,proof_producers_implemented=True,
        verified_bindings=bound,verified_outcome_bindings={phase:item['binding'] for phase,item in authority.items()},
        cold_probe_field_calls=200,full_reference_field_calls=6600,full_timing_field_calls=8500,
        model_calls=0,cuda_calls=0,process_launches=0,arrays_decoded=False,**copy.deepcopy(SCOPE))


def fixture_context():
    """Synthetic dictionary only, with the real frozen scalar contracts."""
    # No source import or file read: full SPEC/counts are copied as metadata.
    spec=dict(solver='rk4',precision='float32',batch_size=4,clips=list(CLIPS),seeds=[144123,244123],steps=[50,25],
        shape=[4,34,192],windows_per_chain=16,visible_frames=184,committed_frames=180,first_commit=[0,30],
        later_commit=[20,30],next_history=[10,30],lookahead=[30,34],cold_first=True,gt_prefix=False,
        own_generated_history=True,paired_seed_rule='seed_base + window_index',original_split='train',
        postprocessing=dict(release_blend=0,angular_speed_limit=0,smoothing=0),optimizer_updates=0,
        training_authorized=False,sealed_holdout_read=False,automatic_retries=0,budget_extension=False)
    counts=dict(reference=dict(field_calls=6600,completed_windows=33,completed_chains=2,warmup_calls=200,
        chain_calls=6400,output_shape=[2,4,16,34,192]), timing=dict(field_calls=8500,completed_windows=51,
        completed_chains=3,untimed_gate_calls=3400,measured_warmup_calls=300,measured_chain_calls=4800,
        output_shape=[4,16,34,192]))
    return dict(e176_final=copy.deepcopy(E176_FINAL),protocol=copy.deepcopy(PROTOCOL),input_bank=copy.deepcopy(BANK),
        data_card=copy.deepcopy(CARD),clips=[dict(clip=clip,fixture_only=True) for clip in CLIPS],
        source_bindings={rel:copy.deepcopy(RUNTIME) if rel==RUNTIME['path'] else dict(path=rel,bytes=1,sha256='1'*64)
            for rel in SOURCE_NAMES},spec=spec,resource_caps=dict(wall_seconds=900,field_calls=10000,
            cuda_allocated_bytes=2 << 30,host_rss_bytes=8 << 30,raw_export_bytes=32 << 20),mode_counts=counts)


def fixture_bundle(context, now_epoch):
    """Complete synthetic schema control; never written or used by production."""
    context=copy.deepcopy(context); context_shape(context); number(now_epoch,1)
    issued=datetime.fromtimestamp(int(now_epoch)-10,timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    expires=datetime.fromtimestamp(int(now_epoch)+200,timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    identity=dict(host_id='2'*64,boot_id='11111111-1111-1111-1111-111111111111',
        session_id='22222222-2222-2222-2222-222222222222',gpu_uuid='GPU-33333333-3333-3333-3333-333333333333',
        device_index=0,gpu_name='SYNTHETIC_CONTROL',software=dict(python='3.9',torch='fixture',cuda='fixture',cudnn='fixture',driver='fixture'),
        deterministic_flags=dict(deterministic_algorithms=True,cudnn_deterministic=True,cudnn_benchmark=False,
            allow_tf32=False,training=False,grad_enabled=False),model_sha256=EXPECTED_ENCODER,checkpoint_sha256=EXPECTED_CHECKPOINT,
        **{key:copy.deepcopy(context[key]) for key in ('input_bank','data_card','clips','protocol','source_bindings')})
    proofs={}
    for index,kind in enumerate(KINDS):
        stop=kind.startswith('owned_stop_'); caps=copy.deepcopy(STOP_CAPS) if stop else (
            dict(wall_seconds=60,rss_bytes=1 << 30,export_bytes=1 << 20) if kind=='target' else copy.deepcopy(context['resource_caps']))
        if kind=='source_cost': caps['field_calls']=200
        elapsed=2.01 if kind=='owned_stop_wall' else 1
        created=utc_epoch(issued)-elapsed+.1
        worker=dict(pid=100+index,create_time=created)
        receipt=dict(nonce=str(index+1)*32,owner=dict(pid=50+index,create_time=created-1),worker=worker,
            owned_identities=[dict(pid=200+index,create_time=created-.05),copy.deepcopy(worker)],platform='windows',
            native_containment='WINDOWS_JOB',native_owned_members_after_cleanup=0,cleanup_verified=True,
            remaining_running=[],remaining_zombie=[],cleanup_errors=[],completed=not stop,
            worker_returncode=-9 if stop else 0,stop_reason=('WALL_DEADLINE' if kind=='owned_stop_wall' else 'OWNED_RSS_LIMIT') if stop else None,
            resource_caps=caps,
            observed_worker_tree_peak_rss_bytes=(64 << 20)+1 if kind=='owned_stop_rss' else 32 << 20,
            aggregate_encoded_bytes=1000,automatic_retries=0,budget_extension=False)
        descriptor=dict(schema=qpc.SCHEMA,backend=qpc.BACKEND,host_id=identity['host_id'],boot_id=identity['boot_id'],
            frequency_hz=10000,owner_nonce=receipt['nonce'],owner_pid=receipt['owner']['pid'],
            owner_create_time=float(receipt['owner']['create_time']),owner_start_tick=10000000+index*10000000,
            owner_deadline_tick=10000000+index*10000000+caps['wall_seconds']*10000,wall_seconds=caps['wall_seconds'])
        receipt['owner']['create_time']=descriptor['owner_create_time']
        start=fixture_sample(descriptor,descriptor['owner_start_tick'])
        execution=20050 if kind=='owned_stop_wall' else 8000
        cleanup=50 if kind=='owned_stop_wall' else 2000
        stopped=fixture_sample(descriptor,start['tick']+execution)
        end=fixture_sample(descriptor,stopped['tick']+cleanup)
        members=[dict(**row,exe=str((ROOT/'.venv/Scripts/python.exe').absolute()),
            ppid=receipt['owner']['pid'],first_observed_sample=fixture_sample(descriptor,start['tick']+offset+1),
            ownership='WINDOWS_JOB') for offset,row in enumerate(receipt['owned_identities'])]
        receipt.update(clock_descriptor=descriptor,execution_stop_sample=stopped,
            cleanup_descriptor=dict(schema=qpc.CLEANUP_SCHEMA,descriptor=copy.deepcopy(descriptor),stop_tick=stopped['tick'],
                cleanup_deadline_tick=stopped['tick']+2*descriptor['frequency_hz'],cleanup_grace_seconds=2),
            cleanup_end_sample=end,execution_elapsed_ticks=execution,cleanup_elapsed_ticks=cleanup,
            elapsed_ticks=execution+cleanup,native_clock_verified=True,native_member_observations=members,
            clock_failure=None,native_clock_receipts=[fixture_native_receipt(descriptor,sample)
                for sample in [start,*[row['first_observed_sample'] for row in members],stopped,end]],
            original_popen_cleanup=dict(entered=False,returned=False,verified=True,errors=[]),
            native_sample_count=5,native_attestation_scope='CRITICAL_ENDPOINTS_AND_FIRST_OWNERSHIP')
        if stop:
            observations=dict(cpu_only=True,model_calls=0,cuda_calls=0,arrays_decoded=False,trigger_observed=True)
        elif kind=='target':
            observations=dict(actual_device_query=True,model_calls=0,checkpoint_read=False,archive_read=False)
        else:
            observations=dict(solver='rk4',precision='float32',batch_size=4,clips=list(CLIPS),window_index=0,seed=144123,
                steps=50,shape=[4,34,192],cold_first=True,prefix=None,gt_prefix=False,own_history=False,warmup_calls=0,
                actual_field_calls=200,field_call_indices=list(range(1,201)),optimizer_updates=0,optimizer_present=False,
                gradients_present=False,model_training=False,sealed_holdout_read=False,postprocessing=False,
                finite_output=True,output_dtype='float32',output_shape=[4,34,192],model_hash_before=EXPECTED_ENCODER,
                model_hash_after=EXPECTED_ENCODER,material_rechecked_by_worker=True,
                cuda_allocated_peak_bytes=1024,cuda_reserved_peak_bytes=2048)
            sampling_start=fixture_sample(descriptor,start['tick']+1000)
            sampling_end=fixture_sample(descriptor,start['tick']+6000)
            observations.update(sampling_start_sample=sampling_start,sampling_end_sample=sampling_end,
                sampling_ticks=5000,sampling_seconds_display=.5,native_clock_receipts=[
                    fixture_native_receipt(descriptor,sampling_start),fixture_native_receipt(descriptor,sampling_end)])
        proofs[kind]=dict(schema=EVIDENCE_SCHEMA,kind=kind,fixture_only=True,context_nonce='4'*32,
            issued_utc=issued,expires_utc=expires,identity=copy.deepcopy(identity),
            producer=dict(path=PRODUCERS[kind],bytes=1,sha256='4'*64),supervisor=receipt,observations=observations,
            raw_capture=dict(path=PROOF_ROOT+'/'+kind+'_capture.json',bytes=1,sha256='5'*64))
    review=dict(schema=REVIEW_SCHEMA,status='PASS_CURRENT_TARGET_STOP_AND_SOURCE_COST',fixture_only=True,
        context_nonce='4'*32,issued_utc=issued,expires_utc=expires,identity=copy.deepcopy(identity),
        producer=dict(path=PRODUCERS['independent_review'],bytes=1,sha256='6'*64),reviewer_id='SYNTHETIC_CONTROL_REVIEWER',
        reviewer_process=dict(pid=999,create_time=utc_epoch(issued)+.1),
        reviewed_proof_bindings={k:dict(path=PROOF_PATHS[k],bytes=1,sha256='7'*64) for k in KINDS},
        reviewed_capture_bindings={k:copy.deepcopy(v['raw_capture']) for k,v in proofs.items()},
        reviewed_producer_bindings={k:copy.deepcopy(v['producer']) for k,v in proofs.items()},issues=[],independent=True)
    return dict(schema=EVIDENCE_SCHEMA,fixture_only=True,context_nonce='4'*32,proofs=proofs,independent_review=review)


def fixture_sample(descriptor, tick):
    """Synthetic sample only; never invokes a native or Python elapsed clock."""
    return dict(backend=descriptor['backend'],host_id=descriptor['host_id'],boot_id=descriptor['boot_id'],
        frequency_hz=descriptor['frequency_hz'],tick=tick)


def fixture_native_receipt(descriptor, sample):
    """Synthetic returned API facts for CPU schema tests, without native calls."""
    values=([descriptor['host_id'],descriptor['boot_id']],descriptor['frequency_hz'],sample['tick'],
        descriptor['frequency_hz'],[descriptor['host_id'],descriptor['boot_id']],sample['tick'])
    names=('identity_before','frequency_before','counter_before_validation','frequency_after',
        'identity_after','counter_after_validation')
    return dict(status='NATIVE_SAMPLE_VALIDATED',calls=[dict(api=name,status='RETURNED',value=copy.deepcopy(value))
        for name,value in zip(names,values)])


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    if '--execute' in argv:
        print(json.dumps(dict(status='NOT_ADMITTED',reason='EXECUTION_NOT_IMPLEMENTED',**SCOPE),sort_keys=True))
        return 2
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',help='Canonical workspace-relative JSON request; no path can change proof namespace')
    parser.add_argument('--describe',action='store_true',help='Static scope/schema description; no file reads')
    args=parser.parse_args(argv)
    if args.describe:
        print(json.dumps(dict(schema=SCHEMA,proof_paths=PROOF_PATHS,review_path=REVIEW_PATH,
            producer_paths=PRODUCERS,ttl_seconds=TTL_SECONDS,stop_caps=STOP_CAPS,**SCOPE),sort_keys=True))
        return 0
    try:
        guard=_observe_inherited_guard()
        # Admission checks authoritative producer outcomes before parsing any
        # supplied request, including a request path that aliases a proof.
        request=confined(args.request) if args.request else None
        result=verify_admission(request,guard=guard)
    except (AdmissionError,OSError,KeyError,TypeError,RecursionError,ValueError) as error:
        print(json.dumps(dict(status='NOT_ADMITTED',reason='INVALID_METADATA',error=str(error),**SCOPE),sort_keys=True))
        return 2
    require('numpy' not in sys.modules and 'torch' not in sys.modules,'Default metadata path imported array/model runtime')
    print(json.dumps(result,sort_keys=True)); return 0


if __name__ == '__main__':
    raise SystemExit(main())
