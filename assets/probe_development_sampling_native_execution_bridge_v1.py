"""E227 once-only CPU verification of additive execution bridge components."""
from pathlib import Path
import ast
import hashlib
import importlib
import io
import json
import os
import stat
import sys
import time
import unittest

ROOT=Path(__file__).absolute().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import development_sampling_native_execution_bridge_v1 as bridge
OUT=ROOT/'logs/e227_native_execution_bridge_cpu_20261012'
PRIOR=ROOT/bridge.CPU_NAMESPACE
RECORD='paper-workbench/records/2026-10-12-native-execution-bridge.md'
NEW=[
 'assets/development_sampling_native_execution_bridge_v1.py',
 'assets/development_sampling_owned_job_construction_v1.py',
 'assets/development_sampling_owned_stop_v1.py',
 'tests/regression/development_sampling_native_execution_bridge_v1_checks.py',
 'tests/regression/development_sampling_owned_job_construction_v1_checks.py',
 'tests/regression/development_sampling_owned_stop_v1_checks.py',
 'assets/probe_development_sampling_native_execution_bridge_v1.py']
TESTS=NEW[3:6]
ARTIFACTS={'protocol_v1.json','source_peer_review_v1.json','controls_consumed_v1.json',
 'reconcile_consumed_v1.json',
 'control_receipt_v1.json','actual_outcome_v1.json','actual_independent_review_v1.json',
 'workbench_reconcile_consumed_v1.json','workbench_check_v1.json',
 'outcome_documentation_review_v1.json','root_reconcile_workbench_v1.py','final_receipt_v1.json'}
for index in range(3):ARTIFACTS.update({'controls_%d_stderr_v1.txt'%index,'controls_%d_stdout_v1.json'%index})
PRIOR_FINAL=dict(path=bridge.CPU_NAMESPACE+'/final_receipt_v1.json',bytes=64206,
 sha256='e23ad2766e8b46853eb9ae928b28392ff7728d69cd9955138885f2ba194f00d2')
STAGED=dict(path=bridge.CPU_NAMESPACE+'/staged_native_protocol_v1.json',bytes=155904,
 sha256='3531b6e1af4babd606cf6163a58e229e7a19c3c8e36c25316f90cdbe6981cb3e')


def policy():
    return dict(actual_authority=False,can_launch=False,native_calls=0,gpu_queries=0,
        model_calls=0,optimizer_updates=0,arrays_decoded=False,checkpoint_payload_read=False,
        native_execution_authorized=False,physical_resource_release_certified=False,
        native_actor_sources_modified=False,components_integrated_into_native_actor=False,
        scientific_completion=False,quality='NOT_EVALUATED',full_gradient_scientific_completions='0/2',
        training_admission='NO_GO',automatic_retries=0,budget_extension=False)


def budget(seconds=180):
    end=time.perf_counter()+seconds
    def check():bridge.require(time.perf_counter()<end,'Original bounded CPU preparation deadline')
    return check


def snapshot(path,check):
    path=Path(path);check();before=bridge.identity(bridge.plain(path));check()
    bridge.require(before['size']<=16<<20,'Bounded metadata/runtime image')
    with path.open('rb') as stream:
        bridge.same(bridge.identity(os.fstat(stream.fileno())),before,'snapshot held identity')
        raw=stream.read(before['size']+1);check()
        bridge.same(bridge.identity(os.fstat(stream.fileno())),before,'snapshot terminal identity')
    bridge.same(bridge.identity(bridge.plain(path)),before,'snapshot path terminal identity')
    bridge.require(len(raw)==before['size'],'Exact snapshot size')
    try:name=path.relative_to(ROOT).as_posix()
    except ValueError:name=str(path)
    return dict(binding=dict(path=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),identity=before)


def binding(path):return snapshot(path,budget())['binding']
def resolve(name):return Path(name) if ':' in name else ROOT/name
def load(name):
    bridge.require(name in ARTIFACTS,'Closed saved CPU input name')
    check=budget();row=snapshot(OUT/name,check)
    raw,_=bridge.read_bound(row['binding'],check=check,expected_identity=row['identity'])
    return bridge.strict_json(raw)
def absent(path):
    try:path.lstat()
    except FileNotFoundError:return True
    return False


def publish(name,value):
    bridge.require(name in ARTIFACTS,'Closed CPU artifact name')
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    bridge.require(len(raw)<=4<<20 and sum(p.stat().st_size for p in OUT.iterdir())+len(raw)+(1<<20)<=32<<20,
        'Original aggregate export cap with final reserve')
    with (OUT/name).open('xb') as stream:
        bridge.require(stream.write(raw)==len(raw),'Complete exclusive artifact')
        stream.flush();os.fsync(stream.fileno())
    return binding(OUT/name)


def check_sources(p=None):
    p=load('protocol_v1.json') if p is None else p;check=budget()
    for row in p['sources']:bridge.same(snapshot(resolve(row['binding']['path']),check),row,'frozen E227 source')
    bridge.require(len(p['sources'])<=128 and sum(r['binding']['bytes'] for r in p['sources'])<=16<<20,
        'Unchanged source aggregate limits')
    bridge.require(all(r['binding']['bytes']<=1<<20 for r in p['sources']),'Unchanged per-source cap')
    return p


def check_history(p=None):
    p=load('protocol_v1.json') if p is None else p;check=budget()
    for row in p['protected_snapshots']:
        bridge.same(snapshot(resolve(row['binding']['path']),check),row,'protected history raw and identity')
    bridge.same(binding(ROOT/bridge.FORMAL['path']),bridge.FORMAL,'original formal body')
    bridge.require(absent(ROOT/bridge.NATIVE_NAMESPACE),'No native namespace')
    return dict(files=len(p['protected_snapshots']),bytes=sum(r['binding']['bytes'] for r in p['protected_snapshots']),
        raw_sha256_unchanged=True,identity_five_fields_unchanged=True)


def catalog(path):
    tree=ast.parse((ROOT/path).read_bytes());classes=[]
    for node in tree.body:
        if isinstance(node,ast.ClassDef):
            names=[f.name for f in node.body if isinstance(f,ast.FunctionDef) and f.name.startswith('test_')]
            if names:classes.append((node.name,sorted(names)))
    bridge.require(len(classes)==1,'One current control class per source')
    cls,names=classes[0];bridge.require(len(names)==len(set(names)) and names,'Unique current controls')
    module=path[:-3].replace('/','.')
    return dict(source=path,module=module,test_class=cls,methods=names,
        named_cases=[name+' ('+module+'.'+cls+')' for name in names])


def prepare():
    bridge.require(absent(OUT),'New exclusive CPU namespace')
    check=budget();final_raw,_=bridge.read_bound(PRIOR_FINAL,check=check);prior=bridge.strict_json(final_raw)
    bridge.require(prior['status']=='COMPLETE_NATIVE_PROTOCOL_PRODUCER_CPU_ARCHIVE'
        and prior['archive_complete'] is True,'Previous completed CPU archive')
    stage_raw,_=bridge.read_bound(STAGED,check=check);staged=bridge.strict_json(stage_raw)
    capture=bridge.capture_cpu_baseline(staged,check=check)
    old_bindings=[b for b in prior['artifact_bindings'] if b['path']==bridge.CPU_NAMESPACE+'/protocol_v1.json']
    bridge.require(len(old_bindings)==1,'One bound previous protocol original')
    old_raw,_=bridge.read_bound(old_bindings[0],check=check);old_protocol=bridge.strict_json(old_raw)
    documentation_before=[]
    for bound in prior['documentation_bindings']:
        observed=snapshot(resolve(bound['path']),check)
        bridge.same(observed['binding'],bound,'Prior documentation before new update')
        documentation_before.append(observed['binding'])
    bridge.require(len(prior['artifact_bindings'])==27,'Exact prior closed28')
    bridge.require({x.name for x in PRIOR.iterdir()}=={Path(b['path']).name for b in prior['artifact_bindings']}|{'final_receipt_v1.json'},
        'Exact previous artifact namespace')
    protected={row['binding']['path']:row for row in capture['baseline']['protected_snapshots']}
    for bound in prior['artifact_bindings']+[PRIOR_FINAL]+[b for b in prior['documentation_bindings'] if b['path'].startswith('paper-workbench/records/2026-')]:
        row=snapshot(resolve(bound['path']),check);bridge.same(row['binding'],bound,'Prior saved original')
        protected[bound['path']]=row
    for row in protected.values():bridge.same(snapshot(resolve(row['binding']['path']),check),row,'Protected before new CPU attempt')
    sources={r['binding']['path']:r for r in old_protocol['frozen_probe_sources']}
    for name in NEW:
        ast.parse((ROOT/name).read_bytes());sources[name]=snapshot(ROOT/name,check)
    suites=[catalog(name) for name in TESTS]
    p=dict(schema='e227_native_execution_bridge_cpu_v1',prior_final_binding=PRIOR_FINAL,
        staged_protocol_binding=STAGED,baseline_capture_binding=capture['binding'],
        baseline_current_identity=capture['observed_identity'],baseline_identity_provenance=capture['identity_provenance'],
        sources=[sources[k] for k in sorted(sources)],protected_snapshots=[protected[k] for k in sorted(protected)],
        documentation_before=documentation_before,
        control_interpreter=binding(ROOT/'.venv/Scripts/python.exe'),
        formal_thesis_body=bridge.FORMAL,suites=suites,fresh_control_count=sum(len(s['methods']) for s in suites),
        retained_controls=0,control_attempts_allowed=1,source_count_cap=128,source_input_byte_cap=16<<20,
        source_file_byte_cap=1<<20,raw_export_byte_cap=32<<20,final_reserve_bytes=1<<20,
        original_native_caps=staged['caps'],original_diagnostic_caps=staged['diagnostic_caps'],
        original_outer_watchdog=staged['outer_watchdog'],**policy())
    check_sources(p);check_history(p);OUT.mkdir();return publish('protocol_v1.json',p)


def reviewed():
    p=check_sources();r=load('source_peer_review_v1.json')
    bridge.require(r['status']=='PASS' and r['blocking_findings']==[],'Independent component source review')
    bridge.same(r['protocol_binding'],binding(OUT/'protocol_v1.json'),'Reviewed CPU protocol')
    bridge.same(r['sources'],p['sources'],'Reviewed current source snapshots')
    return p


def assert_cpu_only():
    bridge.require(not any(n=='torch' or n.startswith('torch.') or n=='numpy' or n.startswith('numpy.')
        for n in sys.modules),'No framework imports during CPU component controls')


def controls():
    p=reviewed();before=check_history(p);proto=binding(OUT/'protocol_v1.json')
    bridge.same(binding(Path(sys.executable)),p['control_interpreter'],'Frozen control interpreter')
    marker=publish('controls_consumed_v1.json',dict(attempt=1,automatic_retries=0,protocol_binding=proto))
    results=[];assert_cpu_only()
    for index,s in enumerate(p['suites']):
        module=importlib.import_module(s['module']);bridge.require(module.CASE_FACTS=={},'Fresh empty case facts')
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(getattr(module,s['test_class']))
        bridge.require(suite.countTestCases()==len(s['methods']),'Same AST control catalog')
        log=io.StringIO();start=time.perf_counter_ns();result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
        raw=log.getvalue().encode();elapsed=time.perf_counter_ns()-start
        name='controls_%d_stderr_v1.txt'%index
        with (OUT/name).open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        lines=log.getvalue().splitlines();headers=[line for line in lines if ' ... ' in line]
        passed=(result.wasSuccessful() and result.testsRun==len(s['methods']) and not result.skipped
            and sorted(headers)==sorted(n+' ... ok' for n in s['named_cases'])
            and len([line for line in lines if line.startswith('Ran ')])==1 and lines[-1]=='OK'
            and set(module.CASE_FACTS)==set(s['methods']))
        row=dict(status='PASS' if passed else 'FAIL',tests=result.testsRun,failures=len(result.failures),
            errors=len(result.errors),skipped=len(result.skipped),case_facts=module.CASE_FACTS,
            source=s['source'],catalog=s['named_cases'],elapsed_ns=elapsed,
            raw_log_binding=binding(OUT/name),first_attempt=True)
        row['raw_stdout_binding']=publish('controls_%d_stdout_v1.json'%index,
            {k:row[k] for k in ('status','tests','failures','errors','skipped','source','first_attempt')})
        results.append(row);assert_cpu_only()
    p=check_sources();after=check_history(p);bridge.same(after,before,'Protected history after CPU controls')
    status='PASS' if all(r['status']=='PASS' for r in results) else 'FAIL'
    receipt=dict(status=status,suites=results,tests=sum(r['tests'] for r in results),
        fresh_tests=sum(r['tests'] for r in results),retained_tests=0,control_attempts=1,
        protocol_binding=proto,control_marker_binding=marker,source_peer_binding=binding(OUT/'source_peer_review_v1.json'),
        history_before=before,history_after=after,**policy())
    publish('control_receipt_v1.json',receipt)
    return dict(status=status,tests=receipt['tests'],suite_counts=[r['tests'] for r in results],**policy())


def reconcile():
    bridge.require(absent(OUT/'actual_outcome_v1.json') and absent(OUT/'reconcile_consumed_v1.json'),
        'One saved component reconciliation')
    p=reviewed();history=check_history(p);c=load('control_receipt_v1.json');proto=binding(OUT/'protocol_v1.json')
    bridge.require(set(c)=={'status','suites','tests','fresh_tests','retained_tests','control_attempts',
        'protocol_binding','control_marker_binding','source_peer_binding','history_before','history_after'}|set(policy()),
        'Closed saved controls receipt')
    bridge.require(c['status']=='PASS' and c['tests']==c['fresh_tests']==p['fresh_control_count']
        and all(type(c[k]) is int for k in ('tests','fresh_tests','retained_tests','control_attempts'))
        and c['retained_tests']==0 and c['control_attempts']==1,'Fresh successful controls only')
    bridge.same(c['protocol_binding'],proto,'Saved CPU protocol')
    bridge.same(c['control_marker_binding'],binding(OUT/'controls_consumed_v1.json'),'Saved once marker binding')
    bridge.same(c['source_peer_binding'],binding(OUT/'source_peer_review_v1.json'),'Saved current source peer binding')
    bridge.same(c['history_before'],history,'Current protected before declaration')
    bridge.same(c['history_after'],history,'Current protected after declaration')
    bridge.same(load('controls_consumed_v1.json'),dict(attempt=1,automatic_retries=0,protocol_binding=proto),'Once CPU attempt')
    bridge.require(type(c['suites']) is list and len(c['suites'])==len(p['suites'])==3,'Three separate saved suites')
    for key,value in policy().items():bridge.same(c[key],value,'Saved zero-resource policy '+key)
    control_check=budget()
    for index,(row,suite) in enumerate(zip(c['suites'],p['suites'])):
        bridge.require(type(row) is dict and set(row)=={'status','tests','failures','errors','skipped',
            'case_facts','source','catalog','elapsed_ns','raw_log_binding','first_attempt','raw_stdout_binding'},
            'Closed individual suite receipt')
        bridge.require(row['status']=='PASS' and type(row['tests']) is int and row['tests']==len(suite['methods'])
            and all(type(row[k]) is int and row[k]==0 for k in ('failures','errors','skipped')),
            'All individual suite controls passed')
        bridge.same(row['catalog'],suite['named_cases'],'Exact saved suite catalog')
        bridge.same(row['source'],suite['source'],'Exact current suite source')
        bridge.require(row['first_attempt'] is True and type(row['elapsed_ns']) is int and row['elapsed_ns']>=0,
            'One original CPU harness elapsed interval')
        bridge.require(set(row['case_facts'])==set(suite['methods']),'Exact completed case facts')
        for fact in row['case_facts'].values():
            bridge.require(type(fact) is dict and fact['actual_authority'] is False and fact['can_launch'] is False
                and fact['physical_resource_release_certified'] is False
                and all(type(fact[k]) is int and fact[k]==0 for k in ('native_calls','model_calls','gpu_calls')),
                'Completed CPU facts grant no resource authority')
        bridge.same(row['raw_log_binding'],binding(OUT/('controls_%d_stderr_v1.txt'%index)),'Fixed saved raw control log')
        bridge.same(row['raw_stdout_binding'],binding(OUT/('controls_%d_stdout_v1.json'%index)),'Fixed saved raw control stdout')
        log_raw,_=bridge.read_bound(row['raw_log_binding'],check=control_check)
        stdout_raw,_=bridge.read_bound(row['raw_stdout_binding'],check=control_check)
        lines=log_raw.decode('utf8').splitlines()
        ran=[line for line in lines if line.startswith('Ran ')]
        bridge.require(sorted(line for line in lines if ' ... ' in line)==sorted(name+' ... ok' for name in suite['named_cases'])
            and len(ran)==1 and int(ran[0].split()[1])==len(suite['methods']) and lines[-1]=='OK',
            'Original saved named headers and single runner terminal')
        bridge.same(bridge.strict_json(stdout_raw),
            {k:row[k] for k in ('status','tests','failures','errors','skipped','source','first_attempt')},
            'Actual separate stdout agrees with receipt')
    publish('reconcile_consumed_v1.json',dict(attempt=1,automatic_retries=0,protocol_binding=proto))
    raw,_=bridge.read_bound(STAGED,check=budget());staged=bridge.strict_json(raw)
    source_check=budget();payloads={}
    for row in p['sources']:
        raw,_=bridge.read_bound(row['binding'],check=source_check,expected_identity=row['identity'])
        payloads[row['binding']['path']]=raw
    admission=bridge.audit_staged_entry(staged,payloads=payloads)
    capture=bridge.capture_cpu_baseline(staged,check=budget(),expected_identity=p['baseline_current_identity'])
    preserved=bridge.verify_protected_history(capture,check=budget())
    assert_cpu_only();check_sources();bridge.same(check_history(),history,'Preserved history after real resolver')
    actual=dict(status='PASS_EXECUTION_BRIDGE_COMPONENTS_CPU_ONLY',protocol_binding=proto,
        control_receipt_binding=binding(OUT/'control_receipt_v1.json'),CPU_controls=c['tests'],
        suite_counts=[r['tests'] for r in c['suites']],case_facts_saved_in_control_receipt=True,
        baseline_resolution=dict(binding=capture['binding'],observed_identity=capture['observed_identity'],
            identity_provenance=capture['identity_provenance'],protected_history_verified=preserved),
        native_handoff_admission=admission,job_construction_component_prepared=True,
        owned_STOP_component_prepared=True,original_native_fresh_gates_completed=False,
        actual_STOP_issued=False,actual_job_created=False,current_native_execution_still_blocked=True,
        prior_CPU_controls_counted_as_current=False,history_before=history,history_after=history,**policy())
    publish('actual_outcome_v1.json',actual)
    return dict(status=actual['status'],CPU_controls=c['tests'],native_handoff_status=admission['status'],**policy())


def archive():
    p=check_sources();history=check_history();a=load('actual_outcome_v1.json');w=load('workbench_check_v1.json')
    proto=binding(OUT/'protocol_v1.json');actual=binding(OUT/'actual_outcome_v1.json')
    for name in ('actual_independent_review_v1.json','outcome_documentation_review_v1.json'):
        r=load(name);bridge.require(r['status']=='PASS' and r['blocking_findings']==[],'Independent saved result review')
        bridge.same(r['protocol_binding'],proto,'Review protocol');bridge.same(r['actual_outcome_binding'],actual,'Review actual')
    dr=load('outcome_documentation_review_v1.json')
    bridge.same(dr['workbench_check_binding'],binding(OUT/'workbench_check_v1.json'),'Reviewed documents')
    bridge.require(a['status']=='PASS_EXECUTION_BRIDGE_COMPONENTS_CPU_ONLY' and a['current_native_execution_still_blocked'] is True,
        'CPU component results with explicit native handoff blockers')
    bridge.require(len(w['documentation_bindings'])==8,'Eight current workbench documents')
    for b in w['documentation_bindings']:bridge.same(binding(resolve(b['path'])),b,'Current workbench document')
    bridge.require({p.name for p in OUT.iterdir()}==ARTIFACTS-{'final_receipt_v1.json'},'Exact pre-final artifact namespace')
    return publish('final_receipt_v1.json',dict(status='COMPLETE_NATIVE_EXECUTION_BRIDGE_CPU_ARCHIVE',
        archive_complete=True,actual_status=a['status'],actual_outcome_binding=actual,protocol_binding=proto,
        artifact_bindings=[binding(x) for x in sorted(OUT.iterdir())],documentation_bindings=w['documentation_bindings'],
        source_snapshot=p['sources'],protected_history_after=history,formal_thesis_body=bridge.FORMAL,**policy()))


def main():
    args=sys.argv[1:]
    if args in ([],['--describe']):print(json.dumps(dict(status='DESCRIBE_ONLY_NO_IO',**policy())));return 0
    actions={'--prepare':prepare,'--controls':controls,'--reconcile':reconcile,'--archive':archive}
    if len(args)!=1 or args[0] not in actions:return 2
    value=actions[args[0]]();print(json.dumps(value,sort_keys=True));return 1 if value.get('status')=='FAIL' else 0


if __name__=='__main__':raise SystemExit(main())
