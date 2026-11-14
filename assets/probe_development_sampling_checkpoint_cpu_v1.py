"""E216 bounded CPU checkpoint byte convention and metadata component diagnosis.

No model, Torch, native API, real guard, GPU or sampling is executed. Explicit
stages freeze and consume once; archived partial failures are never retried.
"""
from pathlib import Path
import ast
import hashlib
import io
import json
import os
import sys
import time
import unittest

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT/'logs/e216_checkpoint_cpu_20261012'
PRIOR = ROOT/'logs/e215_observed_model_init_20261012'
RECORD = 'paper-workbench/records/2026-10-12-checkpoint-cpu-decomposition.md'
OLD_RECORD = 'paper-workbench/records/2026-10-12-observed-model-init.md'
NEW = ['assets/development_sampling_checkpoint_inventory_v1.py',
       'tests/regression/development_sampling_checkpoint_inventory_v1_checks.py',
       'assets/probe_development_sampling_checkpoint_cpu_v1.py']
TEST_MODULE = 'tests.regression.development_sampling_checkpoint_inventory_v1_checks'
CHECKPOINT = 'checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar'
CHECKPOINT_BINDING = dict(path=CHECKPOINT, bytes=1878148394,
    sha256='7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9')
ENCODER = '47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
SCOPES = ('identity', 'export_pair', 'combined_proxy')
ROUNDS = 64


def require(ok, message):
    if not ok: raise ValueError(message)


def previous():
    if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
    from assets import probe_development_sampling_native_model_init_v10 as d
    return d


def snapshot(path): return previous().capture_snapshot(path)
def binding(path): return snapshot(path)['binding']
def resolve(path): return previous().resolve(path)
def load(name): return previous().helpers()[1].read_json(OUT/name, max_bytes=4 << 20)


def policy():
    return dict(actual_authority=False, production_wired=False, real_native_guard_measured=False,
        native_worker_launches=0, native_api_calls=0, gpu_queries=0, model_calls=0,
        torch_imported=False, pickle_unpickling_called=False, optimizer_updates=0,
        sealed_outputs_read=False, real_tensor_operations_measured=False,
        real_gradient_or_sampling_measured=False, scientific_completion=False,
        full_gradient_scientific_completions='0/2', quality='NOT_EVALUATED',
        formal_margin='NOT_SET', training_admission='NO_GO', automatic_retries=0,
        budget_extension=False, default_execution_changed=False)


def publish(name, value):
    from assets import development_sampling_export_size_v2 as export
    raw=(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
    require(len(raw)<=4 << 20 and export.export_bytes(OUT)+len(raw)+(1 << 20)<=32 << 20,
        'Bounded CPU evidence with final export reserve')
    with (OUT/name).open('xb') as s:
        require(s.write(raw)==len(raw), 'Complete exclusive evidence'); s.flush(); os.fsync(s.fileno())
    return binding(OUT/name)


def assert_pure():
    require(not any(n=='torch' or n.startswith('torch.') or n=='numpy' or n.startswith('numpy.')
        for n in sys.modules), 'No Torch or NumPy imported in the CPU checkpoint diagnostic')


def check_history():
    require(binding(OUT/'preservation_baseline_v1.json')==load('protocol_v1.json')['preservation_baseline_binding'],
        'Protocol-bound original preservation baseline')
    b=load('preservation_baseline_v1.json')
    previous().recheck_snapshots(b['protected_snapshots'])
    rows=b['protected_snapshots']
    require(binding(ROOT/'article/thesis_draft.md')==b['formal_thesis_body'], 'Formal manuscript unchanged')
    return dict(files=len(rows), bytes=sum(r['binding']['bytes'] for r in rows),
        raw_sha256_unchanged=True, identity_five_fields_unchanged=True)


def check_sources():
    p=load('protocol_v1.json')
    previous().recheck_snapshots(p['frozen_probe_sources'])
    previous().recheck_snapshots(p['stdlib_reference_snapshots'])
    require(binding(PRIOR/'final_receipt_v1.json')==p['prior_final_binding'], 'Immutable E215 final')
    require(all(x.is_file() for x in PRIOR.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in PRIOR.iterdir()}==
        {r['path'] for r in p['immutable_export_bindings']}, 'Exact flat E215 export archive')
    for row in p['immutable_export_bindings']: require(binding(resolve(row['path']))==row, 'Current E215 export bytes')
    from assets import development_sampling_cpu_runtime_v1 as runtime
    require(runtime.recheck_runtime(p['runtime_snapshot']), 'Original runtime eight raw bindings')
    require(binding(ROOT/'.venv/Scripts/python.exe')==p['control_interpreter'], 'Original CPU interpreter bytes')
    require(binding(OUT/'format_preflight_record_v1.json')==p['format_preflight_binding'], 'Saved format preflight record')
    require(p['measurement_source_rows']==json.loads((PRIOR/'protocol_v1.json').read_bytes())['sources'],
        'Original current63 declaration set for the identity proxy')
    assert_pure()
    return p


def fresh_cases():
    tree=ast.parse((ROOT/NEW[1]).read_bytes())
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and
        any(isinstance(b,ast.Attribute) and isinstance(b.value,ast.Name) and
            b.value.id=='unittest' and b.attr=='TestCase' for b in n.bases)]
    require(len(classes)==1, 'One fresh checkpoint control class')
    names=sorted(n.name for n in classes[0].body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_'))
    require(len(names)==len(set(names))==6, 'Six distinct fresh checkpoint controls')
    return [name+' ('+TEST_MODULE+'.'+classes[0].name+')' for name in names]


def prepare():
    d=previous(); require(not OUT.exists(), 'Fresh E216 namespace')
    old=d.load('final_receipt_v1.json'); p=d.check_sources(); d.check_history()
    old_binding=binding(PRIOR/'final_receipt_v1.json')
    require(old_binding['sha256']=='1e237155019ab624fdfbf08a48894de73cd32fccd598b978db4963c1e4f0bde8'
        and old['archive_complete'] and old['actual_status']=='FAIL_ORIGINAL_NATIVE_MODEL_INIT_ATTEMPT',
        'Exact archived E215 initialization failure')
    exports=old['artifact_bindings']+[old_binding]
    require(all(x.is_file() for x in PRIOR.iterdir()) and
        {x.relative_to(ROOT).as_posix() for x in PRIOR.iterdir()}=={r['path'] for r in exports}, 'Closed E215 namespace')
    for r in exports+old['documentation_bindings']: require(binding(resolve(r['path']))==r, 'E215 current archive/documents')
    before=d.load('preservation_baseline_v1.json')
    protected={r['binding']['path']:r for r in before['protected_snapshots']}
    for r in p['sources']: protected[r['binding']['path']]=r
    for r in exports+[binding(ROOT/OLD_RECORD)]: protected[r['path']]=snapshot(resolve(r['path']))
    sources={r['binding']['path']:r for r in p['sources']}
    for name in NEW: sources[name]=snapshot(ROOT/name)
    require(len(sources)<=128 and sum(r['binding']['bytes'] for r in sources.values())<=16 << 20,
        'Original bounded project-source declarations')
    import zipfile,pickletools
    stdlib=[snapshot(Path(m.__file__)) for m in (zipfile,pickletools)]
    checkpoint=snapshot(ROOT/CHECKPOINT)
    require(checkpoint['binding']==CHECKPOINT_BINDING, 'Current fixed E9 raw checkpoint')
    cases=fresh_cases(); assert_pure(); OUT.mkdir()
    preserved=publish('preservation_baseline_v1.json',dict(protected_snapshots=[protected[k] for k in sorted(protected)],
        mutable_workbench_before=old['documentation_bindings'],formal_thesis_body=old['formal_thesis_body']))
    preflight=publish('format_preflight_record_v1.json',dict(scope='READONLY_FORMAT_PREFLIGHT_NOT_TIMED_EXPERIMENT',
        provenance='ROOT_READONLY_TOOL_OUTPUT_BEFORE_PROTOCOL_FREEZE',checkpoint_snapshot=checkpoint,
        archive_bytes=1878148394,zip_entries=2220,data_member='ckpt_e009.tar/data.pkl',data_pickle_bytes=288902,
        data_pickle_sha256='d384b87f78cb4dab2f2cc284279d310911d3f2af2b5fdb49f092864b4ea3f663',
        globals=['collections OrderedDict','torch FloatStorage','torch LongStorage','torch._utils _rebuild_tensor_v2'],
        compression_methods=[0],total_uncompressed_bytes=1877715110,
        byteorder_member='ckpt_e009.tar/byteorder',byteorder='little',metadata_objects_executed=False,
        ordinary_eocd_absolute_offset=1878148372,zip64_locator_present=True,
        zip64_locator=dict(disk=0,offset=1878148296,disks=1),
        zip64_fixed_header_fields=[44,798,45,0,0,2220,2220,152080,1877996216],
        optimizer_payload_read=False))
    value=dict(schema='e216_checkpoint_cpu_protocol_v1',frozen_probe_sources=[sources[k] for k in sorted(sources)],
        stdlib_reference_snapshots=stdlib,stdlib_abi_closure_claimed=False,source_count_cap=128,
        source_input_byte_cap=16 << 20,measurement_source_rows=p['sources'],runtime_snapshot=p['runtime_snapshot'],
        prior_final_binding=old_binding,immutable_export_bindings=exports,checkpoint_snapshot=checkpoint,
        preservation_baseline_binding=preserved,format_preflight_binding=preflight,control_interpreter=p['control_interpreter'],
        expected_encoder_sha256=ENCODER,control_cases=cases,control_attempts_allowed=1,measurement_attempts_allowed=1,
        fixed_cpu_wall_seconds=60,cpu_timer='PERF_COUNTER_NS_DIAGNOSTICS_ONLY',
        cooperative_budget_not_os_watchdog=True,blocking_calls_interruptible=False,
        observed_self_rss_bytes=None,rss_cap_enforced=False,streaming_storage_member_cap_bytes=128 << 20,
        encoder_selected_storage_cap_bytes=1 << 30,encoder_tensor_slice_total_cap_bytes=1 << 30,
        pickle_metadata_cap_bytes=2 << 20,pickle_opcode_cap=100000,
        real_checkpoint_format_preflight_performed=True,format_preflight_is_not_timed_measurement=True,
        one_inventory_scan_and_one_complete_encoder_byte_hash=True,
        initial_inventory_parse_once_and_hash_session_metadata_recheck_once=True,
        byte_hash_uses_ast_extracted_original_nested_tensor_hash=True,
        tensor_adapter_is_cpu_byte_view_not_torch_or_gpu=True,hash_callback_is_counter_only=True,
        metadata_scopes=list(SCOPES),rounds=ROUNDS,observations=ROUNDS*len(SCOPES),
        component_order='IDENTITY_EXPORT_PAIR_COMBINED_PROXY_ROUND_ROBIN',
        combined_proxy_excludes_QPC_STOP_Job_process_RSS=True,
        checkpoint_raw_custody_and_history_checks_outside_component_timer=True,
        current_os_cache_controlled=False,performance_adoption_automatic=False,**policy())
    publish('protocol_v1.json',value)
    return dict(status='FROZEN_CPU_CHECKPOINT_DIAGNOSIS_NOT_EXECUTED',sources=len(sources),protected_files=len(protected),controls=6)


def reviewed():
    p=check_sources(); r=load('source_peer_review_v1.json')
    require(r['status']=='PASS' and r['blocking_findings']==[] and
        r['protocol_binding']==binding(OUT/'protocol_v1.json') and r['frozen_probe_sources']==p['frozen_probe_sources'],
        'Independent frozen source review before one-shot CPU stages')
    return p


def consume(name,p):
    return publish(name,dict(attempt=1,automatic_retries=0,protocol_binding=binding(OUT/'protocol_v1.json')))


def controls():
    p=reviewed(); before=check_history(); consume('controls_consumed_v1.json',p)
    stream=io.StringIO(); started=time.perf_counter_ns()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName(TEST_MODULE))
    raw=stream.getvalue().encode()
    with (OUT/'controls_stderr_v1.txt').open('xb') as s:
        require(s.write(raw)==len(raw),'Complete once-only fresh control log'); s.flush(); os.fsync(s.fileno())
    headers=[line.rsplit(' ... ',1) for line in stream.getvalue().splitlines() if line.startswith('test_') and ' ... ' in line]
    exact=len(headers)==6 and {x[0] for x in headers}==set(p['control_cases']) and all(x[1]=='ok' for x in headers)
    value=dict(status='PASS' if result.wasSuccessful() and not result.skipped and result.testsRun==6 and exact else 'FAIL',
        tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        exact_named_headers=exact,elapsed_ns=time.perf_counter_ns()-started,protocol_binding=binding(OUT/'protocol_v1.json'),
        raw_log_binding=binding(OUT/'controls_stderr_v1.txt'),history_before=before,history_after=check_history(),**policy())
    check_sources(); publish('control_receipt_v1.json',value)
    return {k:value[k] for k in ('status','tests','failures','errors','skipped')}


class CpuBudget:
    def __init__(self):
        self.started=self.last=time.perf_counter_ns(); self.deadline=self.started+60*1000000000
    def check(self,stage):
        now=time.perf_counter_ns()
        require(self.last<=now<self.deadline,'Fixed inclusive CPU deadline/nonregressing timer: '+stage)
        self.last=now


def original_hash():
    path=ROOT/'assets/probe_development_sampling_source_cost_v7.py'
    tree=ast.parse(path.read_bytes())
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='nested_tensor_hash']
    require(len(functions)==1,'One original hash AST definition')
    module=ast.Module(body=functions,type_ignores=[]); env={'hashlib':hashlib}
    exec(compile(module,str(path),'exec'),env)
    return env['nested_tensor_hash']


def measure():
    p=reviewed(); c=load('control_receipt_v1.json')
    require(c['status']=='PASS' and c['tests']==6 and c['exact_named_headers'] and
        c['failures']==c['errors']==c['skipped']==0 and c['protocol_binding']==binding(OUT/'protocol_v1.json')
        and c['raw_log_binding']==binding(resolve(c['raw_log_binding']['path'])),'Exactly six fresh CPU controls')
    before=check_history(); require(snapshot(ROOT/CHECKPOINT)==p['checkpoint_snapshot'],'Original checkpoint raw bytes and inode')
    consume('measurement_consumed_v1.json',p); budget=CpuBudget()
    value=dict(status='FAIL_CPU_CHECKPOINT_DIAGNOSIS',errors=[],observations=[],inventory=None,encoder_hash=None,
        protocol_binding=binding(OUT/'protocol_v1.json'),history_before=before,history_after=None,**policy())
    def timed(label,fn):
        budget.check(label+':before'); started=time.perf_counter_ns()
        partial=dict(stage=label,entered=True,operation_returned=False,elapsed_ns=None,facts=None)
        try:
            result=fn(); partial.update(operation_returned=True,facts=result)
            end=time.perf_counter_ns(); partial['elapsed_ns']=end-started; budget.check(label+':after')
            return dict(scope=label,elapsed_ns=partial['elapsed_ns'],facts=result)
        except BaseException as error:
            if not hasattr(error,'e216_partial'): error.e216_partial=partial
            raise
    try:
        from assets import development_sampling_checkpoint_inventory_v1 as inv
        from assets import development_sampling_identity_plan_v1 as identity
        from assets import development_sampling_export_size_v2 as export
        budget.check('setup')
        plan=identity.compile_plan(p['measurement_source_rows'],p['runtime_snapshot']['files'],root=ROOT)
        holder=[]
        def scan_inventory():
            inventory=inv.scan(ROOT/CHECKPOINT,expected_binding=p['checkpoint_snapshot']['binding'],
                expected_identity=p['checkpoint_snapshot']['identity'],check=lambda:budget.check('inventory_scan'))
            holder.append(inventory); return inventory.receipt()
        value['inventory_scan']=timed('inventory_scan',scan_inventory)
        inventory=holder[0]; value['inventory']=value['inventory_scan']['facts']
        calls=[0,0]
        def counter():
            calls[0]+=1; budget.check('encoder_byte_hash_callback'); calls[1]+=1
        def encoder_hash():
            result=inventory.hash_encoder(nested_hash=original_hash(),check=counter,
                budget_check=lambda:budget.check('encoder_storage_budget'))
            return dict(result,callback_count=calls[0],returned_budget_callbacks=calls[1],adapter_is_not_torch=True)
        result=timed('encoder_byte_hash',encoder_hash)
        value['encoder_hash']=result
        require(result['facts']['sha256']==ENCODER,'CPU encoder byte convention joins original expected hash')
        require(result['facts']['callback_count']==2+16*value['inventory']['encoder_tensor_refs'],
            'Original hash callback formula for the fully observed flat encoder dictionary')
        require(calls[0]==calls[1],'Every successful full hash callback CPU budget check returned')
        def identity_pass(): return identity.check_plan(plan)
        def exports():
            completed=[]
            try:
                for unused in range(2): completed.append(export.export_bytes(PRIOR))
                return dict(bytes=completed)
            except BaseException as error:
                error.e216_export_partial=dict(completed=completed); raise
        def combined():
            completed={}
            try:
                completed['identity']=identity_pass(); completed['export_pair']=exports()
                return completed
            except BaseException as error:
                error.e216_combined_partial=completed; raise
        ops=dict(identity=identity_pass,export_pair=exports,combined_proxy=combined)
        for round_ in range(1,ROUNDS+1):
            for scope in SCOPES:
                row=timed(scope,ops[scope]); row['round']=round_; value['observations'].append(row)
        budget.check('measurement_complete'); value['diagnostic_elapsed_ns']=budget.last-budget.started
        assert_pure(); value['status']='PASS_CPU_CHECKPOINT_DIAGNOSTICS_ONLY'
    except BaseException as error:
        value['errors'].append(dict(stage='measurement',type=type(error).__name__,message=str(error)[:1024],
            partial=getattr(error,'e216_partial',None),tensor_hash_partial=getattr(error,'tensor_hash_receipt',None),
            export_partial=getattr(error,'e216_export_partial',None),combined_partial=getattr(error,'e216_combined_partial',None),
            inventory_partial=getattr(error,'inventory_partial',None),
            inventory_scan_partial=getattr(error,'inventory_scan_partial',None),
            inventory_hash_partial=getattr(error,'inventory_hash_partial',None),
            attempted_hash_callbacks=calls[0] if 'calls' in locals() else 0,
            returned_budget_callbacks=calls[1] if 'calls' in locals() else 0))
    for stage,fn in (('checkpoint_raw',lambda:snapshot(ROOT/CHECKPOINT)==p['checkpoint_snapshot']),
        ('sources',check_sources),('history',check_history),('pure',assert_pure)):
        try:
            result=fn()
            if stage=='checkpoint_raw': require(result,'Stable original checkpoint raw bytes/identity after read')
            if stage=='history': value['history_after']=result
        except BaseException as error:
            value['status']='FAIL_CPU_CHECKPOINT_DIAGNOSIS'
            value['errors'].append(dict(stage=stage,type=type(error).__name__,message=str(error)[:1024]))
    publish('cpu_diagnostic_receipt_v1.json',value)
    return dict(status=value['status'],observations=len(value['observations']),encoder_hash=value['encoder_hash'],errors=value['errors'])


def archive():
    p=check_sources(); h=check_history(); a=load('cpu_diagnostic_receipt_v1.json')
    r=load('actual_independent_review_v1.json'); docs=load('workbench_check_v1.json'); dr=load('outcome_documentation_review_v1.json')
    require(r['status']=='PASS' and r['blocking_findings']==[] and r['actual_outcome_binding']==binding(OUT/'cpu_diagnostic_receipt_v1.json')
        and r['protocol_binding']==binding(OUT/'protocol_v1.json'),'Independent actual CPU outcome review')
    require(dr['status']=='PASS' and dr['blocking_findings']==[] and dr['workbench_check_binding']==binding(OUT/'workbench_check_v1.json'),
        'Independent final documentation review')
    require(dr['actual_outcome_binding']==binding(OUT/'cpu_diagnostic_receipt_v1.json')
        and dr['protocol_binding']==binding(OUT/'protocol_v1.json')
        and dr['driver_binding']==binding(ROOT/NEW[2]),'Current exact outcome/protocol/driver documentation review')
    require(len(docs['documentation_bindings'])==8 and
        sorted(r['path'] for r in docs['documentation_bindings'])==sorted(previous().DOCS+[RECORD]),
        'Seven exact workbench indices and R058')
    for row in docs['documentation_bindings']: require(binding(resolve(row['path']))==row,'Current documentation bytes')
    artifacts=[binding(x) for x in sorted(OUT.iterdir()) if x.is_file()]
    return publish('final_receipt_v1.json',dict(status='COMPLETE_CPU_CHECKPOINT_DIAGNOSIS_ARCHIVE',archive_complete=True,
        actual_status=a['status'],actual_outcome_binding=binding(OUT/'cpu_diagnostic_receipt_v1.json'),
        protocol_binding=binding(OUT/'protocol_v1.json'),source_snapshot=p['frozen_probe_sources'],
        artifact_bindings=artifacts,documentation_bindings=docs['documentation_bindings'],protected_history_after=h,
        formal_thesis_body=load('preservation_baseline_v1.json')['formal_thesis_body'],**policy()))


def main():
    args=sys.argv[1:]
    if args in ([],['--describe']):
        print(json.dumps(dict(status='DESCRIBE_ONLY_NO_IO',**policy()))); return 0
    actions={'--prepare':prepare,'--controls':controls,'--measure':measure,'--archive':archive}
    if len(args)!=1 or args[0] not in actions: return 2
    result=actions[args[0]](); print(json.dumps(result,sort_keys=True))
    return 1 if result.get('status','').startswith('FAIL') else 0


if __name__=='__main__': raise SystemExit(main())
