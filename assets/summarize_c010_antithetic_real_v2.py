"""Consume only accepted v2 JSON evidence. No arrays, models or re-scoring."""
import hashlib
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_one_shot_bridge_v2 as V
from assets.c010_antithetic_owned_worker_v1 import validate_real_handoff


def main():
    B=V.B;run=V.PATHS.output
    owner=B.read(run/'owner_result_v1.json')
    terminal=B.read(V.PATHS.activation/'attempt_terminal_v1.json')
    B.O.require(owner['status']=='PASS_OWNED_ZERO_UPDATE_OBSERVATION' and terminal['status']=='PASS'
        and terminal['runtime_sources_unchanged'] and owner['exits']['all_recorded_owned_identities_exited'],
        'Only a fully accepted exited observation may yield a scientific summary')
    grant=B.read(run/'grant_v1.json')
    validate_real_handoff(run,grant)
    readout=B.read(run/'observation/readout_v1.json')
    worker=B.read(run/'observation/worker_result_v1.json')
    raw,adam=readout['raw'],readout['Adam_formula']
    ve,vo=raw['V_even_sample'],raw['V_odd_sample']
    B.O.require(all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in
        (ve,vo,adam['candidate_sample_trace_variance'],adam['independent_control_sample_trace_variance'])),
        'Finite nonnegative accepted scalar readout')
    def change(ratio):return None if ratio is None else 100*(1-ratio)
    transactions=[row['transaction'] for row in worker['branches']]
    files=[run/'owner_result_v1.json',V.PATHS.activation/'attempt_terminal_v1.json',run/'grant_v1.json',
        run/'observation/worker_result_v1.json',run/'observation/readout_v1.json',run/'observation/completion_v1.json',
        run/'observation/gradients/layout.json']
    files += sorted((run/'observation/gradients').glob('z*.json'))
    out=ROOT/'logs/c010_antithetic_real_v2_readback_CPU_20261107_v1';out.mkdir(exist_ok=False)
    ns=V.namespace();contract,_=ns['prepared'](V.PATHS)
    for row in contract['runtime_source_bindings']:B.checked(row)
    report=dict(status='ACCEPTED_REAL_V2_EIGHT_BRANCH_ZERO_UPDATE_JSON_READBACK',
        actual=dict(root_forwards=owner['actual_research_model_calls'],VJPs=owner['actual_research_VJPs'],
                    updates=0,generation=0,quality_scores=0),
        raw_estimator=dict(V_even=ve,V_odd=vo,V_odd_over_V_even=None if ve==0 else vo/ve,
            equal_cost_independent_variance_estimate=raw['independent_two_draw_variance_estimate'],
            antithetic_over_independent=raw['antithetic_over_independent'],
            descriptive_variance_reduction_percent=change(raw['antithetic_over_independent']),
            conditionally_favorable_sample=vo>ve,population_certificate=False),
        same_state_Adam_formula=dict(candidate_variance=adam['candidate_sample_trace_variance'],
            control_variance=adam['independent_control_sample_trace_variance'],
            candidate_over_control=adam['candidate_over_control'],
            descriptive_variance_reduction_percent=change(adam['candidate_over_control']),
            L2=adam['L2'],source_step_unchanged=adam['source_step_unchanged'],
            mathematical_bias_correction_step=adam['mathematical_bias_correction_step'],
            precision=adam['precision'],actual_optimizer_step=False),
        averaged_gradient_L2=readout['averaged_gradient_L2'],clipping_scales=readout['clipping_scales'],
        coordinates=readout['coordinates'],active_parameters=readout['active_parameters'],
        None_parameter_names=readout['None_parameter_names'],verified_content_passes=readout['verified_gradient_content_passes'],
        actual_parent_authentication=worker['actual_parent_authentication'],
        all_branch_start_RNG_digests_identical=len({x['branch_start_rng'] for x in transactions})==1,
        all_branch_end_RNG_digests_identical=len({x['body_end_rng'] for x in transactions})==1,
        resources=worker['observed_resource_maxima'],preflight=grant['preflight'],
        owner_supervision_seconds=owner['elapsed_seconds'],issuer_to_terminal_seconds=terminal['seconds'],
        exits=owner['exits'],runtime_sources_unchanged=True,
        limitations=['one fixed training batch, parent, t and other randomness',
            'four antithetic means and two independent controls; candidates and controls share gradients',
            'FP64 formula on stored FP32 gradients/moments, no CUDA optimizer-step replay',
            'no training-sufficiency/objective-mismatch identification or generated-jitter quality conclusion'],
        source_bindings={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        gradient_vectors_reread_for_summary=False,readback_model_calls=0,readback_VJPs=0,readback_updates=0,
        original_v1_STOP_preserved=True,automatic_followup=False,queue=[])
    B.S.save(out/'readback_v1.json',report)
    print(B.json.dumps(dict(status=report['status'],actual=report['actual'],raw=report['raw_estimator'],
        Adam_candidate_over_control=adam['candidate_over_control'],
        Adam_variance_reduction_percent=change(adam['candidate_over_control'])),ensure_ascii=False))


if __name__=='__main__':main()
