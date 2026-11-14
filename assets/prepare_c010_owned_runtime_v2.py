"""Compile/read source and metadata only; never import the v2 runtime actors."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_owned_runtime_R1_R2_CPU_20261103'


def read(path):
    path=Path(path)
    assert path.suffix=='.json' and path.stat().st_size<=1<<20
    return json.loads(path.read_text('utf-8'))


def binding(path):
    path=Path(path).resolve()
    assert path.suffix in ('.py','.json','.jsonl','.md','.txt') or path.name=='STOP_REQUESTED'
    assert 'sealed' not in str(path).lower()
    return dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def verify(row):
    assert binding(row['path'])=={k:row[k] for k in ('path','bytes','sha256')},row['path']


def save(name,value):
    raw=json.dumps(value,indent=2,allow_nan=False).encode()
    assert len(raw)<=1<<20
    with (OUT/name).open('xb') as stream:stream.write(raw)


def node(tree,kind,name):
    return next(n for n in tree.body if isinstance(n,kind) and n.name==name)


def method(tree,cls,name):
    return node(node(tree,ast.ClassDef,cls),ast.FunctionDef,name)


def dump(value):return ast.dump(value,include_attributes=False)


def main():
    assert not OUT.exists(),'Exclusive source/metadata preparation'
    review_root=ROOT/'logs/c010_admission_gap_review_CPU_20261103'
    prior=read(review_root/'final_handoff_v1.json')
    assert prior['status']=='SOURCE_METADATA_ADMISSION_REVIEW_COMPLETE_NO_GO_R1_R2_AND_NO_AUTHORIZATION'
    frozen=prior['immutable_bindings_verified']+prior['artifacts']+[prior['record'],binding(review_root/'final_handoff_v1.json')]
    frozen=list({row['path']:row for row in frozen}.values())
    for row in frozen:verify(row)
    paths=[ROOT/'assets/c010_owned_runtime_control_v2.py',ROOT/'assets/c010_owned_backend_v2.py',Path(__file__)]
    control,backend,preparer=[ast.parse(path.read_text('utf-8')) for path in paths]
    old_control=ast.parse((ROOT/'assets/c010_owned_runtime_control_v1.py').read_text('utf-8'))
    old_backend=ast.parse((ROOT/'assets/c010_owned_backend_v1.py').read_text('utf-8'))
    for path,tree in zip(paths,(control,backend,preparer)):compile(tree,str(path),'exec')
    for tree in (control,backend,preparer):
        for value in tree.body:
            if isinstance(value,(ast.Import,ast.ImportFrom)):
                names=[n.name for n in value.names] if isinstance(value,ast.Import) else [value.module]
                assert not any(name.split('.')[0] in ('torch','numpy','models','trainers','datasets') for name in names)
    for name in ('PipePump','BoundedBootstrapSink','RuntimeIO'):
        assert dump(node(control,ast.ClassDef,name))==dump(node(old_control,ast.ClassDef,name))
    for name in ('current_identity','verify_descendant','observe_tree','stop_known','attest','closed_gate'):
        assert dump(node(control,ast.FunctionDef,name))==dump(node(old_control,ast.FunctionDef,name))
    for name in ('authorize','install_io','enter_phase'):
        assert dump(method(control,'Context',name))==dump(method(old_control,'Context',name))
    cls=node(backend,ast.ClassDef,'OwnedBackend')
    for value in cls.body:
        if isinstance(value,ast.FunctionDef) and value.name not in ('_check','_event','run_owned'):
            assert dump(value)==dump(method(old_backend,'OwnedBackend',value.name)),value.name
    check=copy.deepcopy(method(backend,'OwnedBackend','_check'))
    assert ast.unparse(check.body[0]).startswith('self.context.observe_resources(')
    check.body=check.body[1:]
    assert dump(check)==dump(method(old_backend,'OwnedBackend','_check'))
    event=copy.deepcopy(method(backend,'OwnedBackend','_event'))
    event.body=[value for value in event.body if not (isinstance(value,ast.If) and 'self.context.resource_snapshot()' in ast.unparse(value))]
    assert dump(event)==dump(method(old_backend,'OwnedBackend','_event'))
    run=copy.deepcopy(method(backend,'OwnedBackend','run_owned'))
    final=next(value for value in run.body if isinstance(value,ast.Try))
    assert ast.unparse(final.finalbody[0])=='self.context.observe_resources(torch, self.device, force=True)'
    final.finalbody=final.finalbody[1:]
    assert dump(run)==dump(method(old_backend,'OwnedBackend','run_owned'))
    assert ast.unparse(node(control,ast.FunctionDef,'owner_main').body[0])=='closed_gate(plan, permit)'
    assert 'LIVE_OWNED_RUNTIME_ENABLED' in ast.unparse(node(control,ast.FunctionDef,'child_main').body[0])
    switch=next(v for v in control.body if isinstance(v,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='LIVE_OWNED_RUNTIME_ENABLED' for t in v.targets))
    assert switch.value.value is False
    transport=node(control,ast.FunctionDef,'_spawn_role_transport')
    assignments=[v for v in ast.walk(transport) if isinstance(v,ast.Assign)
        and any(ast.unparse(t)=='parent.child_deadline' for t in v.targets)]
    assert len(assignments)==1
    assert ast.unparse(assignments[0].value)=="min(child_started + 60, parent.phase_deadline, parent.grant['worker_active_deadline'])"
    popen=next(v for v in ast.walk(transport) if isinstance(v,ast.Call) and ast.unparse(v.func)=='subprocess.Popen')
    assert assignments[0].lineno<popen.lineno
    before_popen=[v for v in ast.walk(transport) if isinstance(v,ast.Call) and ast.unparse(v.func)=='parent.check' and v.lineno<popen.lineno]
    assert any(v.lineno>assignments[0].lineno for v in before_popen)
    ctx_check=ast.unparse(method(control,'Context','check'))
    assert 'now < self.child_deadline' in ctx_check and 'phase_deadline=reported_deadline' in ctx_check
    assert 'self.child_deadline, reported_deadline' in ctx_check
    owner=node(control,ast.FunctionDef,'owner_main')
    assert "progress['phase_deadline']" in ast.unparse(owner)
    gpu=node(control,ast.FunctionDef,'_post_exit_gpu_observation')
    assert 'remaining - 1' in ast.unparse(gpu) and 'min(3, remaining - 1)' in ast.unparse(gpu)
    assert 'publication_deadline' in ast.unparse(gpu)
    call=next(v for v in ast.walk(owner) if isinstance(v,ast.Call) and ast.unparse(v.func)=='_post_exit_gpu_observation')
    assert ast.unparse(call.args[0])=='started + 7200'
    resources=ast.unparse(method(control,'Context','observe_resources'))
    assert 'cuda.is_initialized()' in resources
    for forbidden in ('reset_peak_memory_stats','empty_cache','synchronize','manual_seed','get_rng_state','set_rng_state'):
        assert forbidden not in resources
    receipt=next(v for v in ast.walk(owner) if isinstance(v,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=='receipt' for t in v.targets))
    fields={v.arg for v in receipt.value.keywords}
    assert {'owned_exit_observation','worker_observed_resources','post_exit_GPU_background','publication_deadline_monotonic'}<=fields
    child=ast.unparse(node(control,ast.FunctionDef,'child_main'))
    assert child.index('context.install_io()')<child.index('from assets.c010_owned_backend_v2')
    first_import=min(v.lineno for v in ast.walk(method(backend,'OwnedBackend','run_owned')) if isinstance(v,ast.Import)
        and any(n.name in ('numpy','torch') for n in v.names))
    early=next(v.lineno for v in ast.walk(method(backend,'OwnedBackend','run_owned')) if isinstance(v,ast.Call)
        and 'Early IO must already be installed' in ast.unparse(v))
    assert early<first_import
    plan=read(ROOT/'logs/c010_owned_runtime_CPU_20261102_v2/disabled_owned_runtime_plan_v1.json')
    previous_plan=binding(ROOT/'logs/c010_owned_runtime_CPU_20261102_v2/disabled_owned_runtime_plan_v1.json')
    replacements={str((ROOT/'assets/c010_owned_runtime_control_v1.py').resolve()):binding(paths[0]),
                  str((ROOT/'assets/c010_owned_backend_v1.py').resolve()):binding(paths[1])}
    plan['schema']='c010_owned_runtime_disabled_plan_v2'
    plan.update(status='R1_R2_SOURCE_CONTRACTS_IMPLEMENTED_NOT_RUNTIME_VALIDATED',
        runtime_revision='v2_R1_R2_SOURCE_ONLY',entry_source=binding(paths[0]),backend_source=binding(paths[1]),
        previous_disabled_plan_binding=previous_plan,
        source_contract_fixes=['R1_PARENT_AND_OWNER_CONSUMER60S','R2_POST_EXIT_AND_OBSERVED_RESOURCE_RECEIPT'],
        source_contract_fix_runtime_validated=False,
        remaining_runtime_unknowns=prior['runtime_unknowns_not_circular_admission_requirements'],
        completed_CPU_control_primitives_not_to_repeat=True,
        new_fixtures_or_live_probe_required_by_this_preparation=False)
    plan['runtime_source_bindings']=[replacements.get(row['path'],row) for row in plan['runtime_source_bindings']]
    assert all(plan[k] is False for k in ('execution_enabled','training_authorized','execution_ready','stage_bridge_enabled'))
    assert all(plan[k] is None for k in ('owner_budget','output','permit','launcher','attempt_nonce'))
    actual=dict(runtime_actor_imports=0,research_actor_launches=0,IO_installs=0,research_payload_reads=0,
        research_payload_writes=0,model_calls=0,backward_or_VJP=0,optimizer_updates=0,sampling_calls=0,new_scores=0,
        hardware_queries=0,new_fixtures=0,old_tests_repeated=0)
    OUT.mkdir()
    save('disabled_owned_runtime_plan_v2.json',plan)
    save('static_readback_v1.json',dict(status='R1_R2_SOURCE_ONLY_COMPILE_AND_AST_READBACK',compiled_sources=3,
        public_gates_and_numerical_import_order_preserved=True,
        unchanged_primitive_classes=['PipePump','BoundedBootstrapSink','RuntimeIO'],
        unchanged_primitive_functions=['current_identity','verify_descendant','observe_tree','stop_known','attest','closed_gate'],
        numerical_backend_AST_unchanged_after_removing_only_resource_observation_additions=True,
        deadline_assigned_once_before_Popen_and_reported_to_outer_owner=True,
        worker_reported_deadline_includes_original_phase_and_consumer_deadline=True,
        post_exit_probe_inside_original_absolute_publication_deadline=True,
        resource_observer_has_no_CUDA_initialization_peak_reset_sync_or_RNG_calls=True,
        unknown_resource_values_remain_null_with_reasons=True,
        current_runtime_behavior_validated=False,old_primitives_fixture_not_repeated=True,
        actual=actual,sources=[binding(path) for path in paths],
        plan_binding=binding(OUT/'disabled_owned_runtime_plan_v2.json'),immutable_bindings_verified=frozen,
        source_admission='KNOWN_R1_R2_IMPLEMENTATION_GAPS_CLOSED_STATIC_ONLY',
        execution_admission='NO_LIVE_ADMISSION_OR_EXPLICIT_TRAINING_START',
        no_new_scientific_quality_evidence=True))
    for row in frozen:verify(row)
    assert not any(k.startswith('assets.c010_owned_') for k in sys.modules)
    assert not any(k.split('.')[0] in ('torch','numpy','models','trainers','datasets') for k in sys.modules)
    print('R1_R2_SOURCE_ONLY: three compiled sources; old v1 bindings preserved; no actors/tests/hardware/model invoked')


if __name__=='__main__':main()
