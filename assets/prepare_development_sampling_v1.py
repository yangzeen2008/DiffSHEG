"""Source-bound CPU preparation for four-source E9 sampling comparisons.

Default: metadata and file hashes only. An explicit owned CPU check decodes the
already-reviewed input bank. Real model execution is not admitted by this v1.
"""
from __future__ import annotations

import argparse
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
    sys.path.insert(0, str(ROOT))
SCHEMA = 'development_sampling_preparation_v1'
LOG_REL = 'logs/e176_development_sampling_preparation_20261011'
OUT_REL = 'bvh_output/root_motion_validation/development_sampling_cpu_check_v2'
PRIOR_REL = 'logs/e175_development_condition_bank_20261011/condition_bank_final_receipt_v1.json'
PRIOR_SHA = '53fb0ab7c76250ba3b680d45f2e7b19276264aefb2efa20f329227348608854b'
BANK_REL = 'bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/inputs.npz'
BANK_SHA = '8878e5760399a9fafd7120bc8409054acf8171f9fe45ae5e75267cfc42703b67'
QUALITY_POLICY_SHA = '2d55b5b94941d92b68a6d03db8a4ce9d255df3bc7585c86e520f2a625da8970d'
FIXED_CLIPS = ['1_wayne_0_114_114', '2_scott_0_104_104', '3_solomon_0_81_81', '4_lawrence_0_87_87']
NEW_SOURCES = (
    'assets/prepare_development_sampling_v1.py',
    'assets/development_sampling_runtime_v1.py',
    'assets/development_sampling_quality_v1.py',
    'tests/regression/development_sampling_contract_v1_checks.py',
    'tests/regression/development_sampling_runtime_v1_checks.py',
    'tests/regression/development_sampling_quality_v1_checks.py',
    'assets/development_condition_bank_v1.py',
    'assets/development_condition_bank_supervisor_v1.py',
    'utils/rollout_process_supervisor.py',
)
CPU_CAPS = dict(wall_seconds=60, rss_bytes=1 << 30, export_bytes=32 << 20)
MAX_METADATA_BYTES = 1 << 20
SCOPE = dict(training_authorized=False, optimizer_updates=0, postprocessing=False,
    sealed_holdout_read=False, default_promotion_authorized=False,
    unexamined_claim=False, never_trained_claim=False, independent_session_claim=False,
    formal_noninferiority_claim=False, generalization_claim=False,
    quality_margin_status='NOT_SET', raw_jerk_has_improvement_direction=False,
    engineering_screen='STRICT_ZERO_OBSERVED_COMPONENT_DEGRADATION',
    engineering_screen_is_scientific_admission=False)


class PreparationError(ValueError):
    pass


def require(value, message):
    if not value:
        raise PreparationError(message)


def equal(left, right):
    return json.dumps(left,sort_keys=True,allow_nan=False,separators=(',',':')) == json.dumps(
        right,sort_keys=True,allow_nan=False,separators=(',',':'))


def policy_hash(policy):
    return hashlib.sha256(json.dumps(policy,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def strict_json(path):
    def pairs(rows):
        result = {}
        for k, v in rows:
            require(k not in result, 'Duplicate JSON key: ' + k)
            result[k] = v
        return result
    path=Path(path)
    require(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=MAX_METADATA_BYTES, 'Bounded regular metadata JSON')
    def finite_float(raw):
        value=float(raw);require(math.isfinite(value),'Nonfinite JSON number');return value
    def bounded_int(raw):
        require(len(raw.lstrip('-'))<=20,'Bounded integer metadata');return int(raw)
    return json.loads(path.read_text(encoding='utf8'), object_pairs_hook=pairs,
        parse_float=finite_float,parse_int=bounded_int,
        parse_constant=lambda x: (_ for _ in ()).throw(PreparationError('Nonfinite JSON: '+x)))


def confined(rel, root=ROOT):
    require(type(rel) is str and rel and '\\' not in rel and ':' not in rel,
        'Relative POSIX path required')
    p = Path(rel)
    require(not p.is_absolute() and '..' not in p.parts and p.as_posix() == rel,
        'Canonical confined path required')
    base = Path(root).resolve()
    out = base / p
    require(out.resolve().is_relative_to(base) and not any(x.is_symlink() for x in [out, *out.parents]),
        'Symlink or path escape')
    return out


def binding(path, root=ROOT, check=lambda: None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Regular file required: '+str(path))
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            check(); h.update(block)
    after = path.stat()
    require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns), 'File changed while hashing')
    return dict(path=path.relative_to(root).as_posix(), bytes=after.st_size, sha256=h.hexdigest())


def verify(item, root=ROOT, check=lambda: None):
    require(type(item) is dict and set(item)=={'path','bytes','sha256'}, 'Exact file binding')
    require(type(item['bytes']) is int and item['bytes']>0 and type(item['sha256']) is str
        and re.fullmatch('[0-9a-f]{64}',item['sha256']) is not None, 'Typed positive binding')
    require(binding(confined(item['path'], root), root, check)==item, 'Binding changed: '+item['path'])


def expected_inputs(prior):
    return {k:prior[k] for k in ['bank','data_card','completion','actual_entry','owned_supervisor',
        'independent_content_review','independent_content_capture','independent_resource_review']}


def validate_protocol(value, *, root=ROOT, check=lambda: None):
    """No NumPy, Torch, cache, model, GPU or export work on the default path."""
    value = strict_json(value) if not isinstance(value, dict) else value
    keys = {'schema','experiment','status','execution_ready','prior','inputs','source_bindings',
        'clips','spec','resource_caps','mode_counts','quality_policy','scope','cpu_caps','prospective_plan'}
    require(set(value)==keys and value['schema']==SCHEMA and value['experiment']=='E-176', 'Protocol schema')
    require(value['status']=='CPU_PREPARED_GPU_TARGET_VERIFIER_PENDING' and value['execution_ready'] is False,
        'This frozen v1 cannot admit real GPU execution')
    require(equal(value['scope'],SCOPE) and equal(value['cpu_caps'],CPU_CAPS), 'Fixed typed scope and CPU limits')
    require(value['prior']['path']==PRIOR_REL and value['prior']['sha256']==PRIOR_SHA, 'Exact E175 final seal')
    verify(value['prior'],root,check)
    prior = strict_json(confined(PRIOR_REL,root))
    require(prior['status']=='COMPLETE_INDEPENDENTLY_VERIFIED_CPU_CONDITION_BANK', 'E175 completed')
    require(value['inputs']==expected_inputs(prior), 'Exact independently reviewed E175 inputs')
    for item in value['inputs'].values(): verify(item,root,check)
    require(value['inputs']['bank']['path']==BANK_REL and value['inputs']['bank']['sha256']==BANK_SHA
        and value['inputs']['bank']['bytes']==16433451, 'Fixed selected bank')
    card = strict_json(confined(value['inputs']['data_card']['path'],root))
    completion = strict_json(confined(value['inputs']['completion']['path'],root))
    require(card['bank']==completion['bank']==value['inputs']['bank'] and completion['data_card']==value['inputs']['data_card'],
        'Bank/card/completion join')
    require([r['clip'] for r in card['clips']]==FIXED_CLIPS and equal(value['clips'],card['clips']), 'Fixed typed four nominations')
    require(len(card['entries'])==64 and card['model_calls']==card['cuda_calls']==0, 'Reviewed input scope')
    policy=value['quality_policy']
    require(policy_hash(policy)==QUALITY_POLICY_SHA, 'Exact predeclared quality policy')
    require(type(policy) is dict and policy.get('formal_margin')=='NOT_SET'
        and policy.get('engineering_policy')==SCOPE['engineering_screen']
        and type(policy.get('numerical_quality_margin')) in (int,float)
        and policy['numerical_quality_margin']==0 and policy.get('raw_jerk_direction')=='NONE',
        'No perceptual/GT-identity margin substitution')
    require(set(value['source_bindings'])==set(NEW_SOURCES), 'Exact CPU source whitelist')
    for rel,item in value['source_bindings'].items():
        require(rel==item['path'], 'Path-key/source binding identity')
        verify(item,root,check)
    from assets import development_sampling_runtime_v1 as runtime
    try:runtime.validate_metadata(value)
    except runtime.IncompleteRun as error:raise PreparationError(str(error)) from error
    verify(value['prospective_plan'],root,check)
    study = strict_json(confined(value['prospective_plan']['path'],root))
    require(study['execution_ready'] is False and study['future_gpu_dispatches_this_turn']==0,
        'Prospective plan does not dispatch')
    check()
    return value


def load_bank(protocol, *, root=ROOT, check=lambda: None):
    """Explicit CPU contents path; no model or learned encoder is instantiated."""
    import zipfile
    import numpy as np
    from assets.development_condition_bank_v1 import BANK_SPEC, validate_bank
    protocol=validate_protocol(protocol,root=root,check=check)
    path=confined(protocol['inputs']['bank']['path'],root)
    with zipfile.ZipFile(path) as archive:
        members=archive.infolist()
        require(len(members)==len(BANK_SPEC) and {m.filename for m in members}=={k+'.npy' for k in BANK_SPEC},
            'Exact bounded input archive members')
        for m in members:
            dtype,shape=BANK_SPEC[m.filename[:-4]]
            require(not m.flag_bits&1 and m.file_size<=math.prod(shape)*np.dtype(dtype).itemsize+16384,
                'Bounded unencrypted numeric bank')
    with np.load(path,allow_pickle=False,max_header_size=16384) as arrays:
        bank={k:arrays[k] for k in BANK_SPEC}
    check()
    audit=validate_bank(bank,protocol['clips'])
    verify(protocol['inputs']['bank'],root,check)
    return bank,audit


def validate_owned_adapter(adapter, result, protocol_before, protocol):
    ledger=result.get('owned_identities')
    require(type(ledger) is list and ledger and all(type(r.get('pid')) is int
        and r['pid']>0 and type(r.get('create_time')) in (int,float)
        and math.isfinite(r['create_time']) and r['create_time']>0 for r in ledger),
        'Owned PID/create-time ledger required')
    require(result.get('completed') is True and result.get('cleanup_verified') is True
        and result.get('native_owned_members_after_cleanup')==0
        and not result.get('remaining_running') and not result.get('remaining_zombie'), 'Empty owned terminal process tree')
    require(adapter['status']=='CPU_BANK_ADAPTER_VERIFIED_REQUIRES_PARENT_CLEANUP'
        and adapter['schema']==SCHEMA and adapter['bank']==protocol['inputs']['bank']
        and adapter['protocol']==protocol_before and adapter['nonce']==result['nonce']
        and type(adapter['worker_pid']) is int and adapter['worker_pid'] in {r['pid'] for r in ledger},
        'Owned adapter output/nonce/descendant PID/protocol join')


def cpu_worker(protocol_path, output):
    output=Path(output).absolute()
    require(output==confined(OUT_REL), 'Fixed fresh CPU output')
    require(os.environ.get('DIFFSHEG_CPU_OWNER_NONCE') and os.environ.get('DIFFSHEG_CPU_OWNER_PID')
        and os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'Owned CPU supervisor required')
    started=float(os.environ['DIFFSHEG_CPU_STARTED_MONOTONIC'])
    wall=float(os.environ['DIFFSHEG_CPU_WALL_SECONDS'])
    require(math.isfinite(started) and 0<=time.monotonic()-started and math.isfinite(wall)
        and 0<wall<=CPU_CAPS['wall_seconds'], 'Inherited inclusive CPU limit')
    def check():
        require(time.monotonic()-started<wall, 'Inclusive CPU deadline')
        require(not (output/'stop_requested.json').exists(), 'Owned stop requested')
    protocol_before=binding(Path(protocol_path),check=check)
    protocol=validate_protocol(protocol_path,check=check)
    bank,audit=load_bank(protocol,check=check)
    require('torch' not in sys.modules, 'CPU loader must not import Torch')
    from assets.development_sampling_quality_v1 import POLICY
    require(POLICY==protocol['quality_policy'], 'Runtime metric policy matches frozen protocol')
    require('torch' not in sys.modules, 'Metric policy import must not import Torch')
    shapes={k:dict(dtype=str(v.dtype),shape=list(v.shape),bytes=v.nbytes) for k,v in bank.items()}
    del bank
    require(binding(Path(protocol_path),check=check)==protocol_before, 'Protocol changed during CPU check')
    validate_protocol(protocol,check=check)
    value=dict(status='CPU_BANK_ADAPTER_VERIFIED_REQUIRES_PARENT_CLEANUP',schema=SCHEMA,
        bank=protocol['inputs']['bank'],protocol=protocol_before,array_specs=shapes,
        physical_input_audit=audit,quality_policy_verified=True,prediction_arrays_created=0,
        model_calls=0,cuda_calls=0,optimizer_updates=0,quality_evaluated=False,
        gpu_execution_ready=False,nonce=os.environ['DIFFSHEG_CPU_OWNER_NONCE'],worker_pid=os.getpid())
    payload=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('utf8')
    check()
    require(len(payload)<CPU_CAPS['export_bytes']-65536, 'Reserved bounded CPU output')
    path=output/'cpu_bank_adapter.json'
    with path.open('xb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    try: check()
    except BaseException:
        path.unlink();raise
    print(json.dumps(dict(status=value['status'],array_fields=len(shapes),model_calls=0,cuda_calls=0)))


def main(argv=None):
    started=time.monotonic()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',default=str(ROOT/LOG_REL/'protocol_v2.json'))
    parser.add_argument('--cpu-check',action='store_true')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--cpu-worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--output',default=str(ROOT/OUT_REL))
    args=parser.parse_args(argv)
    require(sum([args.cpu_check,args.execute,args.cpu_worker])<=1, 'One explicit mode only')
    if args.execute:
        raise PreparationError('Real GPU entry is not admitted: current target/source-cost verifier and new50 references pending')
    def check():
        require(time.monotonic()-started<CPU_CAPS['wall_seconds'], 'CLI inclusive metadata deadline')
    protocol=validate_protocol(args.protocol,check=check)
    if args.cpu_worker:
        cpu_worker(args.protocol,args.output);return
    if args.cpu_check:
        require(Path(args.output).absolute()==confined(OUT_REL), 'Fixed exclusive output')
        completion_path=ROOT/LOG_REL/'cpu_adapter_completion_v2.json'
        require(not completion_path.exists(), 'CPU completion is exclusive; no repeated job')
        protocol_before=binding(Path(args.protocol),check=check)
        from assets.development_condition_bank_supervisor_v1 import supervise
        remaining=CPU_CAPS['wall_seconds']-(time.monotonic()-started)
        require(remaining>0, 'Parent preparation exhausted CPU deadline')
        result=supervise([sys.executable,'-B',str(Path(__file__).resolve()),'--protocol',args.protocol,
            '--cpu-worker','--output',args.output],args.output,wall_seconds=remaining,
            rss_bytes=CPU_CAPS['rss_bytes'],export_bytes=CPU_CAPS['export_bytes'])
        require(result['completed'] and result['cleanup_verified'], 'CPU adapter incomplete; retain failure proof')
        adapter_path=Path(args.output)/'cpu_bank_adapter.json'
        adapter=strict_json(adapter_path)
        validate_owned_adapter(adapter,result,protocol_before,protocol)
        require(adapter['model_calls']==adapter['cuda_calls']==adapter['optimizer_updates']==adapter['prediction_arrays_created']==0
            and adapter['quality_evaluated'] is False and adapter['gpu_execution_ready'] is False
            and adapter['quality_policy_verified'] is True and len(adapter['array_specs'])==16,
            'CPU output scope')
        card=strict_json(confined(protocol['inputs']['data_card']['path']))
        require(equal(adapter['array_specs'],card['array_audit']['arrays'])
            and equal(adapter['physical_input_audit'],card['array_audit']), 'Exact independently reviewed array/content audit join')
        require(equal(validate_protocol(args.protocol,check=check),protocol)
            and binding(Path(args.protocol),check=check)==protocol_before, 'Final source/input/protocol identity')
        seal=dict(status='COMPLETE_OWNED_CPU_BANK_ADAPTER_REQUIRES_INDEPENDENT_REVIEW',
            protocol=protocol_before,adapter=binding(adapter_path,check=check),
            supervisor=binding(Path(args.output)/'supervisor_receipt.json',check=check),
            cleanup_verified=True,outer_elapsed_seconds_before_seal=time.monotonic()-started,
            owned_tree_peak_rss_bytes=result['process_tree_peak_rss_bytes'],
            worker_aggregate_encoded_bytes=result['encoded_total_bytes_with_receipt'],
            model_calls=0,cuda_calls=0,optimizer_updates=0,quality_evaluated=False,gpu_execution_ready=False)
        payload=(json.dumps(seal,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('utf8')
        require(len(payload)+result['encoded_total_bytes_with_receipt']<=CPU_CAPS['export_bytes'], 'Final inclusive encoded budget')
        check()
        with completion_path.open('xb') as stream:
            stream.write(payload);stream.flush();os.fsync(stream.fileno())
        try:check()
        except BaseException:
            completion_path.unlink();raise
        print(json.dumps(dict(status='COMPLETE_OWNED_CPU_BANK_ADAPTER_CHECK',cpu_supervisor=result['status'],
            elapsed_seconds=result['elapsed_seconds_before_terminal_seal'],peak_rss_bytes=result['process_tree_peak_rss_bytes'],
            model_calls=0,cuda_calls=0,quality_evaluated=False,gpu_execution_ready=False)));return
    print(json.dumps(dict(status='PASS_METADATA_ONLY_NO_DISPATCH',schema=SCHEMA,execution_ready=False,
        array_decoded=False,model_calls=0,cuda_calls=0,output_created=False)))


if __name__=='__main__':
    main()
