"""Read metadata/source/trace only; preserve the consumed run's native records."""
import ast
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_one_shot_bridge_v1 as B


def main():
    out=ROOT/'logs/c010_antithetic_first_stop_readback_CPU_20261107_v1'
    out.mkdir(exist_ok=False)
    contract,refs=B.prepared(B.PATHS)
    run=B.PATHS.output
    owner=B.read(run/'owner_result_v1.json')
    terminal=B.read(B.PATHS.activation/'attempt_terminal_v1.json')
    restoration=B.read(run/'setup/A_nine/parent_restoration.json')
    grant=B.read(run/'grant_v1.json')
    trace_path=run/'worker_stdout.txt';trace=trace_path.read_text(encoding='utf-8')
    B.O.require(trace_path.stat().st_size<=1 << 20 and 'Resource admission floor: GPU_free_bytes' in trace,
                'Exact retained failure trace')
    fn=next(n for n in ast.parse(Path(B.O.__file__).read_text(encoding='utf-8')).body
            if isinstance(n,ast.FunctionDef) and n.name=='_execute_bound')
    calls=[(i,n) for i,n in enumerate(fn.body) if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)]
    index,admission=next((i,n) for i,n in calls if ast.unparse(n.value)=='budget.check(preflight=True)')
    mkdir_index=next(i for i,n in calls if ast.unparse(n.value)=='output.mkdir(exist_ok=False)')
    B.O.require(index<mkdir_index and f'line {admission.lineno}, in _execute_bound' in trace and
                not (run/'observation').exists(), 'Stopped before observation directory, ledger or any dispatch')
    blueprint=B.read(B.checked(refs['blueprint']))
    expected=blueprint['reference_restore_anchor']
    B.O.require(all(restoration[key]==expected[key] for key in
        ('model','parent_adam','trainable_layout','rng_after_restore')), 'Four original restoration anchors')
    B.O.require(owner['status']==terminal['status']=='STOP' and owner['exits']['all_recorded_owned_identities_exited']
        and owner['updates']==0 and terminal['runtime_sources_unchanged'], 'Closed consumed attempt')
    B.O.require(owner['actual_research_model_calls'] is None and owner['actual_research_VJPs'] is None,
                'Native missing counters are retained, never rewritten as measured zeros')
    for row in contract['runtime_source_bindings']:B.checked(row)
    files=[run/'owner_result_v1.json',B.PATHS.activation/'attempt_terminal_v1.json',
        run/'setup/A_nine/parent_restoration.json',run/'grant_v1.json',
        B.PATHS.activation/'exclusive_owner_claim_v1.json',trace_path]
    report=dict(status='FIRST_REAL_ATTEMPT_STOP_BEFORE_FORWARD_NO_RETRY',
        actual_cold_restore_reached=True,serialized_restoration_anchors_match=True,
        full_parent_authentication_receipt_saved=False,
        observation_calls=dict(root_forwards=0,VJPs=0,updates=0,
            evidence_origin='DERIVED_FROM_BOUND_TRACE_BEFORE_DIRECTORY_LEDGER_OR_FORWARD_VJP_DISPATCH',
            native_owner_forward_counter=None,native_owner_VJP_counter=None),
        generated_clips=0,quality_scores=0,antithetic_variance_evidence=False,
        failure=dict(stage='post_restore_pre_observation_resource_admission',
            source_line=admission.lineno,reason='GPU_free_bytes floor re-applied after owned model/Adam loading',
            post_restore_GPU_free_bytes=None,threshold_bytes=10 << 30,
            interpretation='Admission-floor phase error; neither an actual nine-term graph memory failure nor proof that the graph fits'),
        preflight=grant['preflight'],owner_supervision_seconds=owner['elapsed_seconds'],
        issuer_to_terminal_seconds=terminal['seconds'],
        maximum_sampled_tree_RSS_bytes=owner['maximum_observed_tree_RSS_bytes'],
        actual_CUDA_allocator_peak_bytes=None,exits=owner['exits'],claim_consumed=True,
        runtime_sources_unchanged=True,real_run_retried=False,
        source_bindings={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        preparation_error_retained=str(ROOT/'logs/c010_antithetic_pre_issuance_stop_20261107_v1.json'),
        readback_model_calls=0,readback_VJPs=0,readback_payload_reads=0,queue=[])
    B.S.save(out/'readback_v1.json',report)
    print(B.json.dumps(dict(status=report['status'],derived_observation_counts=report['observation_calls'],
        all_exited=owner['exits']['all_recorded_owned_identities_exited'],registered=owner['exits']['recorded_identities'],
        real_retry=False),ensure_ascii=False))


if __name__=='__main__':main()
