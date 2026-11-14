"""Static source/historical-resource review; no torch, model or live probes."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_antithetic_feasibility_CPU_20261107_v1'
OLD=ROOT/'logs/c010_C7_real_graph_zero_update_20261107_v3'
BOUND=ROOT/'logs/c010_C7_real_20261107_single_v1/bound_sources'


def bind(p):
    b=p.read_bytes()
    return dict(path=str(p.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())


def read(p):
    assert p.stat().st_size<4*1024*1024
    return json.loads(p.read_text(encoding='utf-8'))


def save(name,obj):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    assert not OUT.exists()
    paths=[OLD/'worker_result_v1.json',OLD/'scope_v1.json',OLD/'completion_v1.json',
        ROOT/'assets/verify_c010_c7_real_graph_v3.py',ROOT/'assets/c010_c7_readonly_training_state_v1.py',
        ROOT/'utils/c010_auxiliary_bundle_real_backend_v1.py',
        BOUND/'models/flow_matching.py',BOUND/'models/transformer.py',BOUND/'trainers/ddpm_beat_trainer.py',
        ROOT/'assets/analyze_c010_E64_noise_Adam_readout_v1.py',
        ROOT/'paper-workbench/records/2026-10-14-original-cfm-b1-joint-and-finite-point-review.md',
        ROOT/'paper-workbench/records/2026-11-07-c010-antithetic-cfm-discrimination-design.md']
    bindings=[bind(p) for p in paths]
    worker,scope,completed=[read(p) for p in paths[:3]]
    assert completed['result_binding']==bind(paths[0])
    assert worker['status']=='C7_REAL_RESTORE_AND_ONE_BATCH_GRAPH_PASS_ZERO_UPDATE_NOT_QUALITY'
    assert worker['batch']==16 and worker['model_calls']==worker['VJPs']==1 and worker['updates']==0
    fm=(BOUND/'models/flow_matching.py').read_text(encoding='utf-8')
    transformer=(BOUND/'models/transformer.py').read_text(encoding='utf-8')
    guard=(ROOT/'assets/c010_c7_readonly_training_state_v1.py').read_text(encoding='utf-8')
    assert 'x1 = torch.randn_like(x0)' in fm and 't_continuous = torch.rand(' in fm
    assert 'expr_cond = (expression - t_expand * exp_noise_t).detach()' in transformer
    assert 'self.opt.expression_only = True' in transformer
    assert 'self.opt.expCondition_gesture_only' in transformer
    assert 'current[name].copy_(saved)' in guard and 'for handle in self.handles: handle.remove()' in guard
    n=156042224  # Historical E296 count only, not a fresh model inventory.
    one=n*4
    result=dict(schema='c010_antithetic_static_feasibility_v1',
        status='CONDITIONALLY_FEASIBLE_NOT_IMPLEMENTED_OR_ADMITTED',
        historical_observation=dict(source=bind(paths[0]),seven_term_graph=True,original_nine_graph_not_observed_here=True,
            elapsed_seconds=worker['elapsed_seconds'],elapsed_is_not_per_VJP_benchmark=True,
            CUDA_allocated_peak_bytes=worker['peak_CUDA_allocated_bytes'],
            CUDA_reserved_peak_bytes=worker['peak_CUDA_reserved_bytes'],RSS_at_end_bytes=worker['process_RSS_bytes'],
            new_eight_branch_peak_unknown=True),
        static_memory_estimate=dict(historical_parameter_coordinates=n,current_parameter_count_verified=False,
            bytes_per_FP32_gradient=one,eight_gradient_files_bytes=8*one,
            reference_source='E296 historical full-network count; require actual names/shapes/layout before use.',
            single_live_graph=True,all_eight_graphs_resident=False,
            reduction_block_coordinates=262144,raw_bytes_per_gradient_block=262144*4,
            reduction_temporary_memory_proposal_bytes=256<<20,
            output_gradient_mmap=False,read_only_parent_moments_mmap=True,
            two_moment_arrays_reference_bytes=2*one,extra_full_moment_spill_files=0,
            moment_mmap_pages_count_toward_RSS=True),
        source_deltas=[
            'Use original A_nine total object, not the C7 seven-term selection.',
            'Instance-local training_losses copy replaces exactly Gaussian and flow-time draw assignments with fixed supplied tensors; all numerical expressions otherwise unchanged.',
            'Four private Gaussian generators and one private flow-time generator; sign all192 endpoint coordinates, not time covariance.',
            'Restore per-branch CPU/CUDA/Python/NumPy RNG and mutable option values; same branch shape and prefix construction.',
            'Per-branch existing buffer transaction restores all BN buffers and removes temporary hooks; no permanent train/eval switch.',
            'Restore or drop trainer-held graph attributes after each VJP; no eight-graph accumulation.',
            'Keep original expression-to-gesture detach and every existing stop-gradient; do not claim a full mathematical derivative through those paths.',
            'Preserve per-parameter None masks; require the same active set across eight branches for this initial design. Do not silently zero-fill Adam-inactive parameters.',
            'Eight immutable FP32 flat gradient files with exact name/shape/offset tables, hashes and completion flags; partial files not accepted.',
            'Two streamed CPU passes: raw variance and six averaged-gradient norms, then clipping and six same-state Adam formula directions.',
            'FP64 mathematical readout from FP32 stored gradients/moments; not a bitwise CUDA update replay.',
            'No optimizer.step, trainer.update/step, backward accumulation, model checkpoint, generation or scoring entry.'
        ],
        proposed_limits=dict(owner_seconds=1200,active_worker_seconds=960,cleanup_seconds=120,
            setup_and_publication_allowance_seconds=120,model_root_calls=8,parameter_VJPs=8,
            batch=16,updates=0,minimum_GPU_free_MiB=10240,minimum_host_available_bytes=16<<30,
            host_RSS_bytes=12<<30,cuda_allocated_bytes=8<<30,cuda_reserved_bytes=9<<30,
            total_new_output_bytes=8<<30,JSON_single_file_bytes=1<<20,
            largest_gradient_file_bytes=1<<30,CPU_reduction_temporary_bytes=256<<20,
            no_deadline_extension=True,no_automatic_retry=True),
        proposal_not_activation=True,current_hardware_readiness_checked=False,
        resource_claim='Historical one-graph evidence and byte arithmetic support a bounded design, not an8-call runtime guarantee.',
        still_unimplemented=['Exact adapter and all-nine graph binding','Frozen generator seeds and device-state receipts',
            'Options/RNG/trainer-graph transaction integration','Immutable gradient IO and streaming reductions',
            'Original Adam metadata/None-mask handling','Independent owner, STOP and resource accounting'],
        zero_update_observation_scientifically_justified_only_as_conditional_estimator_screen=True,
        quality_or_training_admitted=False,execution_enabled=False,executable_entry=None,permit=None,claim=None,
        actual=dict(model_calls=0,VJPs=0,updates=0,new_gradient_vectors=0,Adam_directions_computed=0,
            new_generation=0,new_scores=0,arrays_or_weights_loaded=0,old_tests_rerun=0),queue=[])
    assert result['proposed_limits']['active_worker_seconds']+result['proposed_limits']['cleanup_seconds']+result['proposed_limits']['setup_and_publication_allowance_seconds']==1200
    assert 8*one+(1<<30)<result['proposed_limits']['total_new_output_bytes']
    assert not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules)
    assert all(bind(Path(b['path']))==b for b in bindings)
    OUT.mkdir()
    save('feasibility_v1.json',result)
    save('completion_v1.json',dict(status=result['status'],source_bindings=bindings,inputs_unchanged=True,
        assessor_source=bind(Path(__file__)),output_binding=bind(OUT/'feasibility_v1.json'),
        actual_model_calls=0,actual_VJPs=0,updates=0,old_checks_rerun=0,hardware_queried=False,queue=[]))
    print(json.dumps(dict(status=result['status'],one_FP32_gradient_GiB=one/(1<<30),
        eight_gradients_GiB=8*one/(1<<30),historical_CUDA_peak_GiB=worker['peak_CUDA_allocated_bytes']/(1<<30),
        owner_seconds_proposed=1200,actual_model_calls=0,actual_VJPs=0,updates=0)))


if __name__=='__main__':main()
