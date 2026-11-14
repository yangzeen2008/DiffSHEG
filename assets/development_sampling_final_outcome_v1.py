"""E183 file-backed outer authority. Import and pure validation have no I/O.

Canonical PASS bytes alone never authorize a later phase. Every explicit
consumer first verifies the immutable outer receipt, original child birth,
native clock facts, complete source cluster and original publication custody.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

from assets import development_sampling_qpc_contract_v1 as qpc

NAMESPACE = 'logs/e183_final_outcome_admission_20261011'
PROOF_ROOT = NAMESPACE + '/current_gpu_proofs'
CLUSTER_PATH = NAMESPACE + '/source_cluster_manifest_v1.json'
PHASES = ('target', 'owned_stop_wall', 'owned_stop_rss', 'source_cost',
    'preprobe_review', 'independent_review')
PUBLICATION_PATHS = {phase: tuple(PROOF_ROOT+'/'+phase+suffix for suffix in
    (('.json', '_capture.json') if phase in PHASES[:4] else ('.json',))) for phase in PHASES}
OUTCOME_PATHS = {phase: NAMESPACE+'/administrative_'+phase+'/dispatch_postpublication_seal.json'
    for phase in PHASES}
RECEIPT_PATHS = {phase: NAMESPACE+'/administrative_'+phase+'/dispatch_receipt.json' for phase in PHASES}
SOURCE_PATHS = tuple(sorted((
    'assets/development_sampling_final_outcome_v1.py',
    'assets/development_sampling_qpc_dispatch_v3.py',
    'assets/development_sampling_admission_v7.py',
    'assets/development_sampling_preprobe_v7.py',
    'assets/review_development_sampling_proofs_v7.py',
    'assets/probe_development_sampling_owned_stop_v7.py',
    'assets/probe_development_sampling_target_v7.py',
    'assets/probe_development_sampling_source_cost_v7.py',
    'assets/development_sampling_qpc_contract_v1.py',
    'assets/development_sampling_shared_metadata_v6.py',
    'assets/development_sampling_owned_clock_v1.py',
    'assets/development_condition_bank_supervisor_v1.py',
    'utils/rollout_process_supervisor.py',
    'assets/prepare_development_sampling_v1.py',
    'assets/development_sampling_runtime_v1.py',
    'assets/development_sampling_quality_v1.py',
    'tests/regression/development_sampling_contract_v1_checks.py',
    'tests/regression/development_sampling_runtime_v1_checks.py',
    'tests/regression/development_sampling_quality_v1_checks.py',
    'assets/development_condition_bank_v1.py',
    'models/__init__.py', 'models/transformer.py', 'models/flow_matching.py',
    'datasets/__init__.py', 'datasets/rotation_converter.py', 'utils/__init__.py',
    'utils/motion_metrics.py', 'utils/rotation_repair.py', 'utils/prefix_conditioning.py')))
SCHEMA = 'development_sampling_administrative_final_outcome_v1'
TERMINAL_SCHEMA = 'development_sampling_owned_publication_terminal_v1'
CLUSTER_SCHEMA = 'development_sampling_complete_source_cluster_v1'
CAPS = {'metadata': dict(wall_seconds=65, rss_bytes=1 << 30, export_bytes=1 << 20),
    'cold200': dict(wall_seconds=900, rss_bytes=8 << 30, export_bytes=32 << 20)}
SEAL_KEYS = ('schema', 'status', 'fixture_only', 'phase', 'cluster_manifest',
    'administrative_receipt', 'original_child', 'operations', 'terminal_returncode',
    'original_handle_returncode', 'descriptor', 'execution_stop_sample', 'cleanup',
    'final_sample', 'clock_receipts', 'successful_hot_samples_not_exported', 'resource_caps',
    'observed_tree_peak_rss_bytes', 'observed_encoded_bytes', 'publication_terminal',
    'errors', 'final_seal_write_excluded', 'automatic_retries', 'budget_extension')


class OutcomeError(ValueError):
    pass


def require(value, message):
    if not value:
        raise OutcomeError(message)


def keys(value, names):
    require(type(value) is dict and set(value) == set(names), 'Closed final-outcome fields required')


def integer(value, low=0, high=qpc.MAX_TICK):
    require(type(value) is int and low <= value <= high, 'Exact bounded outcome integer required')
    return value


def binding_shape(value, path=None):
    keys(value, ('path', 'bytes', 'sha256'))
    rel = value['path']
    require(type(rel) is str and rel and ':' not in rel and '\\' not in rel
        and not rel.startswith('/') and all(part not in ('', '.', '..') for part in rel.split('/')),
        'Confined relative outcome binding required')
    require(path is None or rel == path, 'Exact phase binding path required')
    integer(value['bytes'], 0 if rel == 'utils/__init__.py' else 1, 1 << 20)
    require(type(value['sha256']) is str and re.fullmatch('[0-9a-f]{64}', value['sha256']) is not None,
        'Exact digest required')
    if value['bytes'] == 0:
        require(rel == 'utils/__init__.py' and value['sha256'] == hashlib.sha256(b'').hexdigest(),
            'Only exact known empty model initializer is allowed')
    return value


def _action(guard, label, action):
    require(guard is not None and callable(getattr(guard, 'guarded_action', None)),
        'Inherited original raw-clock Guard required for file authority')
    return guard.guarded_action('final_outcome:'+label, action)


def _read(path, root, guard):
    root = Path(root).absolute(); path = Path(path)
    path = path if path.is_absolute() else root/path
    require(path.is_relative_to(root), 'Outcome path must remain in root')
    def read():
        for ancestor in (path.parent, *path.parent.parents):
            info = ancestor.lstat()
            require(stat.S_ISDIR(info.st_mode) and not ancestor.is_symlink()
                and not getattr(info, 'st_file_attributes', 0) & 0x400, 'Plain outcome ancestors required')
        before = path.lstat()
        require(stat.S_ISREG(before.st_mode) and not path.is_symlink()
            and not getattr(before, 'st_file_attributes', 0) & 0x400 and 0 <= before.st_size <= 1 << 20,
            'Bounded plain authority file required')
        with path.open('rb') as stream:
            opened = os.fstat(stream.fileno()); raw = stream.read((1 << 20)+1)
        after = path.lstat()
        signature = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        require(signature(before) == signature(opened) == signature(after) and len(raw) == before.st_size,
            'Authority file changed during read')
        return raw, dict(st_dev=before.st_dev, st_ino=before.st_ino)
    raw, inode = _action(guard, 'stable_read:'+path.name, read)
    bound = _action(guard, 'byte_hash:'+path.name, lambda: dict(path=path.relative_to(root).as_posix(),
        bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
    return raw, binding_shape(bound), inode


def _json(raw, guard):
    def parse():
        def pairs(items):
            value = {}
            for name, item in items:
                require(name not in value, 'Duplicate authority JSON key')
                value[name] = item
            return value
        def constant(value): raise OutcomeError('Nonfinite authority JSON: '+value)
        return json.loads(raw.decode('utf8'), object_pairs_hook=pairs, parse_constant=constant)
    return _action(guard, 'strict_json', parse)


def _verify_binding(binding, root, guard):
    binding_shape(binding)
    raw, current, inode = _read(binding['path'], root, guard)
    require(current == binding, 'Bound authority bytes changed')
    return raw, inode


def _cluster_shape(cluster):
    keys(cluster, ('binding', 'manifest')); binding_shape(cluster['binding'], CLUSTER_PATH)
    value = cluster['manifest']
    keys(value, ('schema', 'namespace', 'fixture_only', 'cluster_id', 'source_bindings',
        'admin_caps', 'automatic_retries', 'budget_extension'))
    require(value['schema'] == CLUSTER_SCHEMA and value['namespace'] == NAMESPACE
        and value['fixture_only'] is False, 'Current actual complete cluster required')
    require(type(value['cluster_id']) is str and re.fullmatch('[0-9a-f]{32}', value['cluster_id']) is not None,
        'Cluster nonce required')
    require(type(value['source_bindings']) is list and
        [row.get('path') for row in value['source_bindings'] if type(row) is dict] == list(SOURCE_PATHS),
        'Exact sorted complete source cluster required; subsets cannot admit')
    for row in value['source_bindings']: binding_shape(row)
    require(value['admin_caps'] == CAPS and type(value['automatic_retries']) is int
        and value['automatic_retries'] == 0 and value['budget_extension'] is False,
        'Original caps and no renewal required')
    return cluster


def load_cluster(root, guard, expected=None):
    if expected is None:
        text = os.environ.get('DIFFSHEG_SOURCE_CLUSTER_BINDING_JSON')
        require(type(text) is str and text, 'Trusted inherited complete-cluster binding is missing')
        expected = _json(text.encode('utf8'), guard)
    binding_shape(expected, CLUSTER_PATH)
    raw, _ = _verify_binding(expected, root, guard)
    cluster = dict(binding=dict(expected), manifest=_json(raw, guard))
    _cluster_shape(cluster)
    verify_cluster(cluster, root, guard)
    return cluster


def verify_cluster(cluster, root, guard):
    _cluster_shape(cluster)
    raw, _ = _verify_binding(cluster['binding'], root, guard)
    require(_json(raw, guard) == cluster['manifest'], 'Manifest changed after binding')
    for row in cluster['manifest']['source_bindings']: _verify_binding(row, root, guard)
    return cluster


def capture_created(path, identity, root, guard):
    require(type(identity) is tuple and len(identity) == 2, 'Original exclusive-created inode required')
    for number in identity: integer(number)
    _, bound, inode = _read(path, root, guard)
    require((inode['st_dev'], inode['st_ino']) == identity, 'Foreign publication inode cannot be sealed')
    return dict(binding=bound, inode=inode)


def _child(value):
    keys(value, ('pid', 'create_time', 'exe'))
    integer(value['pid'], 1, (1 << 31)-1)
    require(type(value['create_time']) is float and math.isfinite(value['create_time'])
        and value['create_time'] > 0, 'Exact observed original birth required')
    require(type(value['exe']) is str and value['exe'] and Path(value['exe']).is_absolute(),
        'Observed original executable required')


def verify_publications(phase, publications, root, guard):
    require(phase in PHASES, 'Closed publication phase')
    require(type(publications) is list and len(publications) == len(PUBLICATION_PATHS[phase]),
        'Complete phase publication custody required')
    for entry, rel in zip(publications, PUBLICATION_PATHS[phase]):
        keys(entry, ('binding', 'inode')); binding_shape(entry['binding'], rel)
        keys(entry['inode'], ('st_dev', 'st_ino'))
        for number in entry['inode'].values(): integer(number)
        _, current_inode = _verify_binding(entry['binding'], root, guard)
        require(current_inode == entry['inode'], 'Original publication custody changed')
    return publications


def make_terminal(phase, publications, root, guard):
    require(os.environ.get('DIFFSHEG_PUBLICATION_PHASE') == phase, 'Inherited exact publication phase required')
    cluster = load_cluster(root, guard)
    import psutil
    def observe():
        process = psutil.Process(os.getpid())
        before = float(process.create_time()); exe = process.exe()
        require(before == float(process.create_time()) and process.is_running(), 'Publisher birth must remain alive')
        return dict(pid=process.pid, create_time=before, exe=exe)
    child = _action(guard, 'publisher_original_birth', observe)
    _child(child); verify_publications(phase, publications, root, guard)
    verify_cluster(cluster, root, guard)
    return dict(schema=TERMINAL_SCHEMA, phase=phase, child=child,
        cluster_manifest=cluster['binding'], publications=publications, revocation_errors=[])


def verify_terminal(terminal, phase, original_child, cluster):
    keys(terminal, ('schema', 'phase', 'child', 'cluster_manifest', 'publications', 'revocation_errors'))
    require(terminal['schema'] == TERMINAL_SCHEMA and terminal['phase'] == phase, 'Exact terminal phase required')
    _child(terminal['child'])
    require(terminal['child'] == {key: original_child[key] for key in ('pid', 'create_time', 'exe')},
        'Publisher terminal must join original suspended child')
    require(terminal['cluster_manifest'] == cluster['binding'] and terminal['revocation_errors'] == [],
        'Terminal cluster and successful custody required')
    require(type(terminal['publications']) is list and len(terminal['publications']) == len(PUBLICATION_PATHS[phase]),
        'Exact complete terminal publication inventory')
    for entry, rel in zip(terminal['publications'], PUBLICATION_PATHS[phase]):
        keys(entry, ('binding', 'inode')); binding_shape(entry['binding'], rel)
        keys(entry['inode'], ('st_dev', 'st_ino'))
        for number in entry['inode'].values(): integer(number)
    return terminal


def _native_receipt(value, descriptor, sample):
    require(type(value) is dict and set(value) in ({'status', 'calls'}, {'status', 'calls', 'loader'}),
        'Closed actual native clock receipt required')
    require(value['status'] == 'NATIVE_SAMPLE_VALIDATED' and value.get('loader', 'LOADED') == 'LOADED',
        'Returned native sample validation required')
    names = ('identity_before', 'frequency_before', 'counter_before_validation',
        'frequency_after', 'identity_after', 'counter_after_validation')
    calls = value['calls']; require(type(calls) is list and len(calls) == 6, 'Six original native API facts required')
    for row, name in zip(calls, names):
        keys(row, ('api', 'status', 'value'))
        require(row['api'] == name and row['status'] == 'RETURNED', 'Native API order and returned state required')
    identity = [descriptor['host_id'], descriptor['boot_id']]
    for index in (0, 4):
        require(type(calls[index]['value']) in (list, tuple) and list(calls[index]['value']) == identity,
            'Native host/boot identity changed')
    for index in (1, 3):
        integer(calls[index]['value'], 1)
        require(calls[index]['value'] == descriptor['frequency_hz'], 'Native frequency changed')
    before = integer(calls[2]['value']); after = integer(calls[5]['value'], before)
    require(after == qpc.require_domain(descriptor, sample), 'Raw sample must be exact returned native counter')


def validate_outcome(seal, phase, cluster):
    _cluster_shape(cluster); keys(seal, SEAL_KEYS)
    require(phase in PHASES and seal['schema'] == SCHEMA and seal['phase'] == phase
        and seal['status'] == 'PASS_ADMINISTRATIVE_FINAL_OUTCOME' and seal['fixture_only'] is False,
        'Successful actual final outcome required; residual or fixture PASS cannot admit')
    require(seal['cluster_manifest'] == cluster['binding'], 'Final outcome belongs to trusted complete cluster')
    binding_shape(seal['administrative_receipt'], RECEIPT_PATHS[phase])
    descriptor = qpc.validate_descriptor(seal['descriptor'])
    caps = CAPS['cold200' if phase == 'source_cost' else 'metadata']
    require(seal['resource_caps'] == caps and descriptor['wall_seconds'] == caps['wall_seconds'], 'Original phase caps required')
    keys(seal['original_child'], ('pid', 'create_time', 'exe', 'ppid', 'first_observed_sample', 'ownership'))
    child = seal['original_child']; _child({key: child[key] for key in ('pid', 'create_time', 'exe')})
    require(child['ppid'] == descriptor['owner_pid'] and type(child['ppid']) is int
        and child['ownership'] == 'OWNED_POPEN_HANDLE' and child['create_time'] >= descriptor['owner_create_time'],
        'Original suspended child parent, birth and handle ownership required')
    born = qpc.require_domain(descriptor, child['first_observed_sample'])
    keys(seal['operations'], ('job_create', 'process_launch', 'original_birth_observation', 'attach_and_resume'))
    for operation in seal['operations'].values():
        keys(operation, ('entered', 'returned'))
        require(operation['entered'] is True and operation['returned'] is True, 'All original launch operations must return')
    require(type(seal['terminal_returncode']) is int and seal['terminal_returncode'] == 0
        and type(seal['original_handle_returncode']) is int and seal['original_handle_returncode'] == 0,
        'Original child must return exact zero before and after cleanup')
    cleanup = seal['cleanup']
    keys(cleanup, ('cleanup_verified', 'remaining_running', 'remaining_zombie',
        'native_owned_members_after_cleanup', 'cleanup_errors', 'cleanup_descriptor',
        'cleanup_end_sample', 'cleanup_elapsed_ticks', 'original_popen_cleanup', 'clock_failure'))
    require(cleanup['cleanup_verified'] is True and cleanup['remaining_running'] == []
        and cleanup['remaining_zombie'] == [] and cleanup['cleanup_errors'] == []
        and type(cleanup['native_owned_members_after_cleanup']) is int
        and cleanup['native_owned_members_after_cleanup'] == 0 and cleanup['clock_failure'] is None,
        'Native Job and original handle cleanup must be verified empty')
    handle = cleanup['original_popen_cleanup']; keys(handle, ('entered', 'returned', 'verified', 'errors'))
    require(type(handle['entered']) is bool and type(handle['returned']) is bool
        and handle['entered'] == handle['returned'] and handle['verified'] is True and handle['errors'] == [],
        'Successful original handle cleanup facts required')
    timing = qpc.timing_values(descriptor, seal['execution_stop_sample'],
        cleanup['cleanup_descriptor'], cleanup['cleanup_end_sample'])
    require(type(cleanup['cleanup_elapsed_ticks']) is int and cleanup['cleanup_elapsed_ticks'] == timing['cleanup_elapsed_ticks'],
        'Exact cleanup ticks required')
    final = qpc.require_domain(descriptor, seal['final_sample'])
    require(born <= seal['execution_stop_sample']['tick'] <= cleanup['cleanup_end_sample']['tick'] <= final
        < descriptor['owner_deadline_tick'], 'Final publication must finish inside original outer interval')
    receipts = seal['clock_receipts']
    require(type(receipts) is list and 1 <= len(receipts) <= 256, 'Bounded actual critical raw ledger required')
    ticks = []
    for row in receipts:
        keys(row, ('status', 'sample', 'native_receipt'))
        require(row['status'] == 'VALIDATED', 'Every retained native clock fact must validate')
        _native_receipt(row['native_receipt'], descriptor, row['sample']); ticks.append(row['sample']['tick'])
    require(ticks[0] == descriptor['owner_start_tick'] and ticks[-1] == final
        and all(a <= b for a, b in zip(ticks, ticks[1:])), 'Original critical ledger must end at final publication sample')
    require(all(tick in ticks for tick in (born, seal['execution_stop_sample']['tick'], cleanup['cleanup_end_sample']['tick'])),
        'Birth, actual stop and cleanup require original native facts')
    integer(seal['successful_hot_samples_not_exported'], 0, 4000000)
    integer(seal['observed_tree_peak_rss_bytes'], 0, caps['rss_bytes'])
    integer(seal['observed_encoded_bytes'], 1, caps['export_bytes'])
    verify_terminal(seal['publication_terminal'], phase, child, cluster)
    require(seal['errors'] == [] and seal['final_seal_write_excluded'] is True
        and type(seal['automatic_retries']) is int and seal['automatic_retries'] == 0
        and seal['budget_extension'] is False, 'No errors, retries or budget renewal permitted')
    return seal


def _join_receipt(receipt, seal):
    keys(receipt, ('schema','status','fixture_only','phase','cluster_manifest','original_child','operations',
        'publication_terminal','descriptor','execution_stop_sample','owned_member_observations',
        'observed_process_returncode','observed_tree_peak_rss_bytes','resource_caps','clock_receipts',
        'successful_hot_samples_not_exported','hot_poll_count','last_hot_poll_fact','clock_failure','cleanup',
        'errors','stop_reason','native_execution_admitted','gpu_evidence_admitted','training_authorized',
        'terminal_postpublication_seal_required','status_scope','automatic_retries','budget_extension'))
    require(type(receipt) is dict and receipt.get('schema') == 'development_sampling_qpc_admin_capture_v1'
        and receipt.get('status') == 'PASS_ADMINISTRATIVE_GUARD_ONLY' and receipt.get('fixture_only') is False,
        'Original actual administrative capture required')
    same = ('phase', 'cluster_manifest', 'original_child', 'operations', 'publication_terminal',
        'descriptor', 'execution_stop_sample', 'cleanup', 'resource_caps', 'observed_tree_peak_rss_bytes', 'errors')
    require(all(receipt.get(key) == seal[key] for key in same), 'Final outcome differs from bound original capture')
    require(type(receipt.get('observed_process_returncode')) is int and receipt['observed_process_returncode'] == 0
        and receipt.get('clock_failure') is False and type(receipt.get('automatic_retries')) is int
        and receipt.get('automatic_retries') == 0 and receipt.get('budget_extension') is False
        and receipt.get('stop_reason') is None and receipt.get('native_execution_admitted') is False
        and receipt.get('gpu_evidence_admitted') is False and receipt.get('training_authorized') is False
        and receipt.get('terminal_postpublication_seal_required') is True
        and receipt.get('status_scope') == 'EXECUTION_CLEANUP_CAPTURE_REQUIRES_POSTPUBLICATION_SEAL',
        'Original captured success and closed authority scope required')
    require(type(receipt.get('clock_receipts')) is list and
        receipt['clock_receipts'] == seal['clock_receipts'][:len(receipt['clock_receipts'])],
        'Final critical ledger must extend original captured facts')


def verify_required(phases, root, guard):
    require(type(phases) in (tuple, list) and phases and len(set(phases)) == len(phases)
        and all(phase in PHASES for phase in phases), 'Exact nonempty required phase set')
    cluster = load_cluster(root, guard); result = {}
    for phase in phases:
        raw, bound, _ = _read(OUTCOME_PATHS[phase], root, guard)
        seal = _json(raw, guard); validate_outcome(seal, phase, cluster)
        receipt_raw, _ = _verify_binding(seal['administrative_receipt'], root, guard)
        _join_receipt(_json(receipt_raw, guard), seal)
        verify_publications(phase, seal['publication_terminal']['publications'], root, guard)
        # Recheck the seal after all dependent reads. A consumed failure is never renewed.
        _verify_binding(bound, root, guard)
        result[phase] = dict(binding=bound, seal=seal)
    verify_cluster(cluster, root, guard)
    return result


def match_record(phase, record, verified):
    keys(verified, ('binding', 'seal')); binding_shape(verified['binding'], OUTCOME_PATHS[phase])
    seal = verified['seal']; child = seal['original_child']
    require(type(record) is dict and record.get('fixture_only') is False, 'Actual canonical record required')
    owner = record.get('reviewer_process') if phase in PHASES[4:] else record.get('supervisor', {}).get('owner')
    require(type(owner) is dict and type(owner.get('pid')) is int and type(owner.get('create_time')) is float
        and owner['pid'] == child['pid'] and owner['create_time'] == child['create_time'],
        'Canonical owner must join original outer suspended child, never nested worker')
    descriptor = seal['descriptor']; identity = record.get('identity', {})
    require(identity.get('host_id') == descriptor['host_id'] and identity.get('boot_id') == descriptor['boot_id'],
        'Canonical host and boot must join final outer authority')
    if phase in PHASES[:4]:
        inner = record['supervisor']; clock = qpc.validate_descriptor(inner['clock_descriptor'])
        require(all(clock[key] == descriptor[key] for key in ('backend', 'host_id', 'boot_id', 'frequency_hz'))
            and clock['owner_pid'] == child['pid'] and clock['owner_create_time'] == child['create_time']
            and clock['owner_start_tick'] >= child['first_observed_sample']['tick']
            and inner['cleanup_end_sample']['tick'] <= seal['execution_stop_sample']['tick'],
            'Nested proof timing and original owner must stay inside captured outer execution')
        raw_entries = {entry['binding']['path']:entry['binding'] for entry in seal['publication_terminal']['publications']}
        require(record.get('raw_capture') == raw_entries[PROOF_ROOT+'/'+phase+'_capture.json'],
            'Canonical raw capture must join original publication custody')
    return True


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO', phase_count=len(PHASES),
        complete_source_count=len(SOURCE_PATHS), execution_ready=False, actual_attempts=0,
        model_calls=0, gpu_calls=0, optimizer_updates=0, training_authorized=False)


if __name__ == '__main__':
    print(json.dumps(describe(), sort_keys=True))
