"""Design-only C32/E32 comparison from existing metadata; never a runner."""
from pathlib import Path
from collections import Counter
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require

OUT = ROOT / 'logs/c010_C32_E32_design_only_20261026'
OLD = ROOT / 'logs/c010_ce2_fixed_single_attempt_20261024T212119Z'
C32 = ROOT / 'logs/c010_c32_calibration_design_20261025/disabled_design_v1.json'


def main():
    started = time.monotonic()
    paths = [OLD / 'enabled_protocol_v1.json', C32,
        OLD / 'actual_run/E_complete_self_history_full_ES_head_8_receipt_v1.json',
        ROOT / 'logs/c010_same_family_evidence_reconciliation_CPU_20261026/causal_gap_decision_v1.json',
        ROOT / 'logs/c010_C32_resource_ready_20261025T043205Z/actual_run/calibration_decision_v1.json',
        ROOT / 'logs/c010_C32_quality_real_20261025T044640Z/final_handoff_v1.json',
        ROOT / 'utils/c010_ce2_stages.py', ROOT / 'utils/c010_original_endpoint_driver.py', Path(__file__)]
    bindings = [file_binding(p) for p in paths]
    require(all(b['bytes'] <= 8 << 20 for b in bindings), 'Bounded metadata/source only')
    require(not OUT.exists(), 'Exclusive design directory')
    OUT.mkdir()
    bounded_json(OUT / 'frozen_inputs_v1.json', dict(inputs=bindings,mode='JSON and source text only; no bound checkpoint payload reads.'))
    read = lambda p: json.loads(p.read_text(encoding='utf8'))
    old = read(paths[0]); c32 = read(C32); receipt = read(paths[2])
    control = read(paths[4]); quality = read(paths[5])
    checks = []

    def check(ok, label):
        require(ok, label); checks.append(label)

    for k in ('parent','residual','optimizer','original_terms'):
        check(old[k] == c32[k], 'C32 and old CE metadata agree: ' + k)
    check(c32['training_sources'] == old['data']['train'], 'Same four training source identities')
    check(c32['updates'] == 32 and old['residual']['initialization_local_seed'] == 241024, 'Fixed32 candidate and common initialization identity')
    check(control['control_optimized'] and len(control['checks']) == 4 and all(x['passed'] for x in control['checks']), 'Saved C32 manipulation passes4/4')
    check(quality['endpoint_update'] == 32 and quality['quality_decision'] == 'REGRESSION_STOP', 'Saved C32 endpoint and full quality retained')
    check(receipt['step'] == 8 and set(receipt) == {'recipe','step','purpose','binding'}, 'E8 receipt is a head binding,not an optimizer-resume receipt')
    schedule = [dict(step=k,source_index=(k-1)%4,pair_seed=261002000+k,field_cap=4800) for k in range(1,33)]
    prior = [x for x in old['schedule'] if x['kind'] == 'endpoint_update']
    check(len(prior) == 8, 'Existing E has eight update slots')
    for a,b in zip(schedule,prior):
        check(a['step'] == b['step'] and a['source_index'] == b['source_index'] and [a['pair_seed']] == b['seeds'] and a['field_cap'] == b['field_cap'], 'First8 E replay schedule slot ' + str(a['step']))
    csteps = [x for x in c32['tasks'] if x['kind'] == 'original_update']
    check(len(csteps) == 32 and [x['source_index'] for x in csteps] == [x['source_index'] for x in schedule], 'Candidate E32 matches C32 source visits and update count')
    check(Counter(x['source_index'] for x in schedule) == {0:8,1:8,2:8,3:8}, 'Balanced original four-source visits')
    check(not set(x['pair_seed'] for x in schedule) & {261004000+s for s in range(4)}, 'No exact train/monitor pair-seed collision')
    ledger = dict(candidate_updates=32,candidate_VJPs=32,training_forward_fields=32*3200,
        training_candidate_recompute_fields=32*1600,training_total_fields=32*4800,
        final_original_monitor_fields=4*8,final_ES_monitor_fields=4*3200,
        learning_and_final_monitors_fields=32*4800+4*8+4*3200,
        conditional_fixed_endpoint_quality_cases=16,conditional_quality_fields=16*1600,
        total_if_both_separate_stages_complete=32*4800+4*8+4*3200+16*1600,
        reused_C32_new_fields=0,reused_zero_and_step8_monitors_new_fields=0,
        extra_replay_or_smoke_fields=0,
        accounting_note='First8 replay is included in32,not24 resumed steps. Logical fields include candidate AD recomputation;not wall time,CUDA replay count or equal-compute claim.')
    check(ledger['learning_and_final_monitors_fields'] == 166432 and ledger['total_if_both_separate_stages_complete'] == 192032, 'Exact proposed logical ledger')
    design = dict(schema='c010_C32_E32_design_only_v1', status='REVIEWABLE_FINITE_BUDGET_CANDIDATE_NOT_ADEQUATE_CAUSAL_TEST_GUARANTEE',
        execution_enabled=False,execution_ready=False,training_authorized=False,executable_entrypoint=None,queued_actions=[],
        estimand='Fixed32-update supervision-package effect in the old34392-parameter head,original C32 versus own-history ES E32;not pure loss-only or convergence effect.',
        why32='C32 is an already completed matched-budget control.32 is a comparability choice,not a power calculation or promise of adequate E optimization.',
        trainable_parameters=34392,parent=old['parent'],residual=old['residual'],optimizer=old['optimizer'],
        data=dict(training=old['data']['train'],development=old['data']['development']),
        E_start='Common original zero-output head,seed241024,fresh empty Adam. No E8 head-only continuation and no C32/W544 initialization.',
        E_schedule=schedule,only_endpoint=32,intermediate_snapshots_role='Replay/trajectory diagnosis only;never choose best on development quality.',
        reuse_conditions=['Existing C32 parent/config/head architecture/optimizer/data/source and C update draw schedule remain exactly bound.',
            'New E zero-head state must equal original CE common initial head;new E8 state must reproduce saved E8 tensor content under the bound execution math.',
            'Reused zero/step8 monitors retain their exact draw roles;no use of development quality for endpoint,LR or gain selection.',
            'C32 comparison uses all existing16 cases,original baseline and all cost coordinates;not only saved five core means.'],
        reuse_mismatch='Stop this reuse design as invalid. Do not silently reset Adam at8,change precision,tolerance,seed,or automatically regenerate C.',
        optimizer_state_policy='Future new run saves own full Adam and head at0..32 so another head-only resume gap is not repeated.',
        monitor_policy=dict(final_step=32,original_seeds=[[261003000+100*s+i for i in range(8)] for s in range(4)],ES_seeds=[261004000+s for s in range(4)],
            same_old_single_pair_monitor=True,ES_monitor_decline_is='Directional diagnostic on exposed finite draws,not an adequate-optimization or distribution-risk proof.',
            new_ES_loss_threshold=None,no_tune_to_this_monitor=True),
        original_quality=old['quality'],quality_stage_auto_start=False,
        physical_strength=dict(both_arm_jerk_correction_rho_necessary_floor=0.05,derived_from_existing_five_percent_goal=True,
            report_E9_and_C32_references_separately=True,meets_floor_is_not_sufficient=True,
            not_interchangeable_with=['normalized coordinate response percent','training loss percent','parameter displacement']),
        logical_ledger=ledger,
        resource_admission=dict(wall_time_and_stage_caps=None,memory_and_output_caps=None,owner_watchdog_runtime=None,
            reason='Design only. Old CE2 time/resource budget is not transferred;fresh hard limits and exact implementation ownership remain unbound. No benchmark or runtime work in this turn.'),
        no_automatic_retry_extension_LR_gain_or_new_sources=True,original_gates_unchanged=True,
        recommendation='Retain as the smallest concrete matched-update candidate. Do not present or launch it as an adequately powered root-cause discriminator;weak or negative results remain limited.',
        current_no_training_scope='No model,AD,training,quality generation,labels,head/Adam tensor reads or new interface fixtures.')
    bounded_json(OUT / 'disabled_comparison_design_v1.json',design)
    outcomes = [
        dict(condition='Lineage or E8 replay mismatch',result='INVALID_REUSE_COMPARISON',meaning='No matched comparison;retain failure,do not auto-repair with more learning.'),
        dict(condition='Any learning or all16 quality cases incomplete',result='INCOMPLETE_OR_NOT_EVALUATED',meaning='No partial quality promotion.'),
        dict(condition='E32 passes original E9 gate AND original full C32 comparison rule',result='FINITE_MATCHED_UPDATE_SUPERVISION_PACKAGE_SUPPORT',meaning='Support only this finite budget,exposed support and combined loss/context intervention;not unique FM root cause or equal-compute superiority.'),
        dict(condition='E32 passes E9 but fails full comparison against C32',result='BENEFIT_WITH_REMAINING_COMPARISON_COSTS_NO_PROMOTION',meaning='Report benefits and costs;no unique superiority claim.'),
        dict(condition='E32 fails original quality and either arm rho below0.05',result='WEAK_EFFECT_FAILURE_INCONCLUSIVE',meaning='Cannot rule out inadequate effective intervention;do not infer target mismatch or auto-extend.'),
        dict(condition='E32 fails quality with both arm rho at least0.05',result='FINITE_CANDIDATE_FAILURE_NOT_UNIVERSAL_TARGET_REFUTATION',meaning='Enough norm is not correct direction or optimization convergence;report ES monitor and amplitude/pose costs,without unique causal attribution.')]
    bounded_json(OUT / 'outcome_interpretation_v1.json',dict(outcomes=outcomes,order='Check integrity/completeness before any quality interpretation.',
        no_existing_scores_reclassified=True,no_loss_threshold_invented=True,not_a_runtime_evaluator=True))
    for b in bindings:
        check(file_binding(b['path']) == b, 'Frozen input unchanged ' + Path(b['path']).name)
    check('torch' not in sys.modules and 'numpy' not in sys.modules, 'No model or array library imported')
    check(time.monotonic()-started < 180, 'Bounded design CPU')
    bounded_json(OUT / 'CPU_design_receipt_v1.json',dict(status='METADATA_AND_LOGICAL_LEDGER_REVIEW_PASS_NOT_RUNTIME_OR_QUALITY',
        checks=len(checks),check_labels=checks,CPU_seconds=time.monotonic()-started,new_model_calls=0,AD=0,updates=0,
        new_checkpoint_or_target_payload_reads=0,queued_actions=[]))
    print(json.dumps(dict(status=design['status'],checks=len(checks),logical_proposed_fields=ledger['total_if_both_separate_stages_complete'],actual_new_fields=0)))


if __name__ == '__main__':
    main()
