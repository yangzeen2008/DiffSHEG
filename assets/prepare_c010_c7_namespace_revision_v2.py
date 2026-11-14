"""Publish new disabled namespace revision and an unexecuted corrected probe.

Keeps the stopped v1 attempt, previous blueprint, sources and scores intact.
No model/array/checkpoint load, source factory replay or real-graph retry.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'logs/c010_C7_namespace_revision_CPU_20261107_v2'
OLD=ROOT/'logs/c010_C7_source_chain_CPU_20261107_v1/source_chain_blueprint_final_v1.json'
STOP=ROOT/'logs/c010_C7_real_graph_zero_update_20261107_v1'


def bind(path):
    raw=path.read_bytes()
    return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(path,value):
    with path.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')


def main():
    OUT.mkdir(exist_ok=True)
    assert {p.name for p in OUT.iterdir()} <= {'preparation_initial_stop_v1.json'}, 'No preparation output overwrite'
    original=json.loads(OLD.read_text(encoding='utf-8'))
    failure=json.loads((STOP/'worker_result_v1.json').read_text(encoding='utf-8'))
    exits=json.loads((STOP/'diagnostic_exit_v1.json').read_text(encoding='utf-8'))
    dependency=ROOT/'logs/c010_C7_dependency_import_CPU_20261107_v1/result_v1.json'
    compatibility=json.loads(dependency.read_text(encoding='utf-8'))
    assert failure['model_calls']==failure['VJPs']==failure['updates']==0
    assert failure['failure']['message']=='No diagnostic descendants' and exits['all_recorded_processes_exited']
    assert compatibility['status']=='C7_DEPENDENCY_IMPORT_CPU_PASS_ALL_SUBPROCESS_PROBES_DENIED'
    assert not compatibility['CUDA_initialized'] and not compatibility['real_graph_retried']
    from assets import c010_c7_execution_backend_v2
    from assets import c010_c7_archive_namespace_v1 as namespace
    namespace.checked_helpers();namespace.loader_method()
    # v1 remains byte-for-byte bound by its stopped-attempt scope.
    old_probe=ROOT/'assets/verify_c010_c7_real_graph_v1.py'
    scope=json.loads((STOP/'scope_v1.json').read_text(encoding='utf-8'))
    assert bind(old_probe)==scope['probe']
    text=old_probe.read_text(encoding='utf-8')
    replacements={"OUT = ROOT/'logs/c010_C7_real_graph_zero_update_20261107_v1'":
                  "OUT = ROOT/'logs/c010_C7_real_graph_zero_update_20261107_v2'",
                  "raise RuntimeError('No diagnostic descendants')":
                  "raise PermissionError('No diagnostic descendants')"}
    for before,after in replacements.items():
        assert text.count(before)==1
        text=text.replace(before,after)
    ast.parse(text)
    probe=ROOT/'assets/verify_c010_c7_real_graph_v2.py'
    with probe.open('x',encoding='utf-8',newline='\n') as stream:stream.write(text)
    plan=copy.deepcopy(original)
    files=['assets/c010_c7_archive_namespace_v1.py','assets/c010_c7_execution_backend_v2.py',
           'assets/c010_c7_runtime_v2.py']
    for name in files:ast.parse((ROOT/name).read_text(encoding='utf-8'))
    plan.update(schema='c010_C7_source_chain_blueprint_v2',
        status='NAMESPACE_REVISION_DISABLED_REAL_GRAPH_NOT_VERIFIED',previous_blueprint_binding=bind(OLD),
        entry_source=bind(ROOT/files[2]),backend_source=bind(ROOT/files[1]),
        namespace_adapter=bind(ROOT/files[0]),
        limited_synthetic_IO_fixture_binding=bind(ROOT/'logs/c010_C7_IO_runtime_CPU_20261107_v1/completion_v1.json'),
        zero_update_diagnostic_stop_binding=bind(STOP/'worker_result_v1.json'),
        dependency_import_CPU_binding=bind(dependency),
        corrected_zero_update_probe_source=bind(probe),corrected_zero_update_probe_executed=False)
    plan['backend_spec']['runtime_backend']=plan['backend_source']
    plan['backend_spec']['remaining_implementation_launch_blockers']=[
        'Real C7 restoration and graph not verified: first diagnostic stopped before model construction.',
        'Corrected zero-update probe is source only; no automatic retry.',
        'Full research owner/handshake/watchdog/STOP/cleanup not validated; no activation.']
    bindings={r['path']:r for r in plan['runtime_source_bindings']}
    for name in files:
        row=bind(ROOT/name);bindings[row['path']]=row
    plan['runtime_source_bindings']=list(bindings.values())
    for section in (plan,plan['backend_spec'],plan['io_manifest_template']):
        assert all(section.get(k) is False for k in ('execution_enabled','training_authorized','execution_ready'))
    assert plan['evaluation_authorized'] is False and not plan['queue']
    assert all(plan.get(k) is None for k in ('permit','activation_id','output_root'))
    final=OUT/'disabled_blueprint_v2.json';save(final,plan)
    save(OUT/'completion_v1.json',dict(status='DISABLED_C7_NAMESPACE_REVISION_PREPARED_NOT_RETRIED',
        previous_blueprint=bind(OLD),new_blueprint=bind(final),corrected_probe=bind(probe),
        stopped_worker=bind(STOP/'worker_result_v1.json'),exits=bind(STOP/'diagnostic_exit_v1.json'),
        dependency_import=bind(dependency),preparation_script=bind(Path(__file__)),
        source_bindings=[bind(ROOT/name) for name in files],
        namespace_guard_exact_helpers=9,unknown_helpers_still_denied=True,
        archive_loader_change='Only exact-path/SHA helper allowlist expression',
        runtime_change='Only worker backend import points to v2; all gates remain closed',
        CPU_preparation_initial_import_stop_retained=True,
        no_real_probe_retry=True,real_model_calls=0,VJPs=0,updates=0,new_quality_scores=0,execution_ready=False,queue=[]))
    print(json.dumps(dict(status='C7_NAMESPACE_V2_PREPARED_REAL_GRAPH_NOT_RETRIED',model_calls=0,updates=0)))


if __name__=='__main__':main()
