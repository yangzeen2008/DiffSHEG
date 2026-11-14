"""Accepted JSON-only cross-recording comparison. Never pool shared-noise runs."""
from pathlib import Path
import hashlib
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_cross_batch_v3 as V
from assets.c010_antithetic_owned_worker_v1 import validate_real_handoff


def main():
    B=V.B;run=V.PATHS.output
    owner=B.read(run/'owner_result_v1.json');terminal=B.read(V.PATHS.activation/'attempt_terminal_v1.json')
    B.O.require(owner['status']=='PASS_OWNED_ZERO_UPDATE_OBSERVATION' and terminal['status']=='PASS'
        and terminal['runtime_sources_unchanged'] and owner['exits']['all_recorded_owned_identities_exited'],
        'Only accepted exited cross-recording observation')
    grant=B.read(run/'grant_v1.json');validate_real_handoff(run,grant)
    current=B.read(run/'observation/readout_v1.json');worker=B.read(run/'observation/worker_result_v1.json')
    baseline_path=ROOT/'logs/c010_antithetic_real_v2_readback_CPU_20261107_v1/readback_v1.json'
    old=B.read(baseline_path)
    rule=B.read(V.PATHS.prep/'interpretation_rule_v1.json')
    B.O.require(rule['criterion']=='raw_ratio_below_1_AND_Adam_formula_ratio_below_1' and
        rule['v3_readout_existed_when_recorded'] is False,'Fixed descriptive comparison rule')
    oldraw=old['raw_estimator']['antithetic_over_independent'];oldadam=old['same_state_Adam_formula']['candidate_over_control']
    newraw=current['raw']['antithetic_over_independent'];newadam=current['Adam_formula']['candidate_over_control']
    def row(label,indices,clips,raw,adam):
        return dict(label=label,indices=indices,source_clips=clips,raw_ratio=raw,Adam_formula_ratio=adam,
            raw_descriptive_reduction_percent=None if raw is None else 100*(1-raw),
            Adam_formula_descriptive_reduction_percent=None if adam is None else 100*(1-adam),
            favorable_sample=raw is not None and adam is not None and raw<1 and adam<1)
    selection=B.read(V.PATHS.prep/'selection_v1.json')
    rows=[row('accepted_baseline_v2',selection['baseline_indices'],selection['baseline_clips'],oldraw,oldadam),
          row('new_cross_recording_v3',selection['training_indices'],selection['source_clips'],newraw,newadam)]
    tx=[r['transaction'] for r in worker['branches']]
    files=[baseline_path,V.BASELINE_EVIDENCE,run/'owner_result_v1.json',run/'observation/readout_v1.json',
        run/'observation/worker_result_v1.json',run/'observation/completion_v1.json',V.PATHS.activation/'attempt_terminal_v1.json',
        V.PATHS.prep/'selection_v1.json',V.PATHS.prep/'interpretation_rule_v1.json',run/'observation/gradients/layout.json']
    files+=sorted((run/'observation/gradients').glob('z*.json'))
    contract,_=V.namespace()['prepared'](V.PATHS)
    for bind in contract['runtime_source_bindings']:B.checked(bind)
    out=ROOT/'logs/c010_antithetic_cross_batch_readback_CPU_20261107_v3';out.mkdir(exist_ok=False)
    report=dict(status='ACCEPTED_CROSS_RECORDING_ZERO_UPDATE_COMPARISON',
        current_actual=dict(root_forwards=8,VJPs=8,updates=0,generation=0,quality_scores=0),
        rows=rows,descriptively_favorable_on_both_recordings=all(r['favorable_sample'] for r in rows),
        source_recordings_disjoint=selection['source_clips_disjoint'],same_speaker=True,
        common_endpoint_time_and_other_randomness=True,within_batch_windows_overlap=True,
        no_pooling_as_independent_replicates=True,population_certificate=False,quality_improvement_verified=False,
        current_raw=current['raw'],current_Adam_formula=current['Adam_formula'],
        current_gradient_norms=current['averaged_gradient_L2'],current_clipping_scales=current['clipping_scales'],
        coordinates=current['coordinates'],active_parameters=current['active_parameters'],None_parameter_names=current['None_parameter_names'],
        verified_content_passes=current['verified_gradient_content_passes'],
        parent_authentication=worker['actual_parent_authentication'],
        all_start_RNG_identical=len({r['branch_start_rng'] for r in tx})==1,
        all_end_RNG_identical=len({r['body_end_rng'] for r in tx})==1,
        resources=worker['observed_resource_maxima'],owner_seconds=owner['elapsed_seconds'],
        issuer_to_terminal_seconds=terminal['seconds'],exits=owner['exits'],runtime_sources_unchanged=True,
        source_bindings={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        gradient_vectors_reread=False,readback_model_calls=0,readback_VJPs=0,readback_updates=0,
        training_sufficiency_or_objective_mismatch_identified=False,automatic_followup=False,queue=[])
    B.S.save(out/'readback_v1.json',report)
    print(B.json.dumps(dict(status=report['status'],rows=rows,
        favorable_on_both_recordings=report['descriptively_favorable_on_both_recordings'],updates=0),ensure_ascii=False))


if __name__=='__main__':main()
