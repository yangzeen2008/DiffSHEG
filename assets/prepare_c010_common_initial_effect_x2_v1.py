"""A single prospective x2 dose DESIGN from saved U32 scalar evidence.

No tensor/array/model/optimizer imports or parameter writes. Existing runtime
protocols remain unchanged and cannot execute this separate design directly.
"""
import argparse
import copy
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
from utils import c010_split_learning_contract_v1 as L
from utils import c010_split_quality_contract_v1 as Q

OUT=ROOT/'logs/c010_common_initial_effect_x2_design_20261025'
OLD=ROOT/'logs/c010_whitened_finite_design_20261025/disabled_learning_design_v1.json'
SCALE=ROOT/'logs/c010_whitened_finite_design_20261025/finite_scale_result_v1.json'
PARTIAL=ROOT/'logs/c010_split_learning_real_20261025T084954Z/independent_partial_CPU_readback_v1/partial_readback_v1.json'
U=ROOT/'logs/c010_split_learning_real_20261025T084954Z/actual_run/worker_result_v1.json'
RESPONSE=ROOT/'logs/c010_real_U32_response_20261025/analysis_result_v1.json'
GPU=ROOT/'logs/c010_repeat_parent_GPU_real_20261025T091909Z/final_handoff_v1.json'
LEARNING=ROOT/'logs/c010_split_learning_runtime_v2_20261025/disabled_protocol_v2.json'
QUALITY=ROOT/'logs/c010_split_quality_runtime_v2_20261025/disabled_template_v2.json'


def check(bindings):
    for b in bindings:require(file_binding(b['path'])==b,'Fixed design input bytes unchanged')


def prepare():
    start=time.monotonic();old=L.read(OLD);cal=L.read(SCALE);audit=L.read(PARTIAL);w=L.read(U);response=L.read(RESPONSE);gpu=L.read(GPU)
    l=L.load(LEARNING);L.sources(l);q=Q.load(QUALITY);Q.sources(q)
    require(gpu['two_actual_parent_loads_validated'] and not gpu['full_learning_runtime_validated'],'Correct repair evidence boundary')
    require(w['updates']==32 and w['scheme_updates']=={L.SCHEMES[0]:32,L.SCHEMES[1]:0}
        and not audit['U_operation_gate_pass'] and len(audit['U_original_operation_checks'])==4,'Specific weak completed U, never a complete old pair')
    require(old['updates_per_scheme']==old['endpoint']==32 and len(old['tasks'])==92,'Unchanged fixed original budget')
    bindings=[file_binding(f) for f in (OLD,SCALE,PARTIAL,U,RESPONSE,GPU,LEARNING,QUALITY,Path(__file__))]
    check(bindings);OUT.mkdir(exist_ok=False)
    rule=dict(schema='c010_common_initial_effect_rule_v1',selection_is_posthoc_training_support_calibration=True,
        evidence_known_before_rule=True,no_independent_or_blind_confirmation_claim=True,
        formula='q=max_s((1e-5+1e-4*baseline_s)/(baseline_s-U32_s)); k=smallest integer power of2 strictly above q, with q>1 and k<=2; otherwise stop design',
        finite_candidate_ceiling=2,scientific_hyperparameter_candidates=1,quality_scores_used_to_choose_factor=False,
        common_factor_for_both_schemes=True,source_specific_scaling=False,add_steps=False,
        no_new_W_or_U_loss_forecast=True,no_scaled_old_weights_or_virtual_quality_result=True,
        execution_enabled=False,training_authorized=False,parameter_updates_permitted=False,bindings=bindings,queued_actions=[])
    bounded_json(OUT/'frozen_design_rule_v1.json',rule)
    rows=[]
    for source in range(4):
        a=next(r['values']['final_loss'] for r in w['monitors'] if r['scheme']=='shared_zero' and r['source_index']==source)
        b=next(r['values']['final_loss'] for r in w['monitors'] if r['scheme']==L.SCHEMES[0] and r['step']==32 and r['source_index']==source)
        decrease=a-b;required=1e-5+1e-4*a
        require(math.isfinite(decrease) and decrease>0,'All prior source effects positive; do not scale a reversed or zero effect')
        recorded=audit['U_original_operation_checks'][source]
        require(recorded['baseline']==a and recorded['final']==b and recorded['passed']==(decrease>required),'Original partial CPU gate record')
        rows.append(dict(source_index=source,baseline=a,U32_final=b,observed_absolute_decrease=decrease,
            original_required_strict_decrease=required,required_over_observed=required/decrease,original_passed=decrease>required))
    ratio=max(r['required_over_observed'] for r in rows)
    require(1<ratio<2,'Only one bounded dyadic increase is supported by this rule')
    factor=2**(math.floor(math.log2(ratio))+1);require(factor==2,'Exactly one x2 candidate, no larger dose')
    oldrates=old['optimizer']['LR_fixed_for_each_scheme'];newrates={s:factor*oldrates[s] for s in L.SCHEMES}
    B=cal['anchor_B'];newB=factor*B
    calibration=dict(schema='c010_common_initial_effect_scalar_design_v1',status='SINGLE_X2_PROSPECTIVE_CALIBRATION_NOT_PREDICTED_TRAINING_SUCCESS',
        observed_sources=rows,maximum_required_over_observed=ratio,selected_common_factor=factor,
        original_anchor_B=B,proposed_anchor_B=newB,old_learning_rates=oldrates,proposed_learning_rates=newrates,
        rate_ratio_W_over_U_preserved=True,no_future_loss_or_quality_prediction=True,
        interpretation='Linear-dose ratio motivates one exploratory increase; changing LR changes later gradients/moments, so no endpoint or operation-pass forecast',
        frozen_rule_binding=file_binding(OUT/'frozen_design_rule_v1.json'))
    bounded_json(OUT/'scalar_calibration_v1.json',calibration)
    design=copy.deepcopy(old)
    design.update(schema='c010_common_initial_effect_x2_learning_design_v1',status='PROSPECTIVE_DESIGN_ONLY_NOT_IMPLEMENTED_OR_TRAINING_ADMITTED',
        original_design_binding=file_binding(OLD),scale_binding=file_binding(OUT/'scalar_calibration_v1.json'),
        execution_enabled=False,execution_ready=False,training_authorized=False,parameter_updates_permitted=False,entrypoint=None,
        common_initial_effect_factor=factor,common_initial_effect_anchor=newB,
        comparison_scope='Same3096 U/W, original objective and Adam, both initial calibration effect scales multiplied by the same fixed2; not equal LR, not per-source/per-step matched effects or objective-causal isolation',
        initial_state='New zero V blocks and independent empty Adam for BOTH groups, exact same frozen C32/E9; do not resume prior U32 or only fill missing W',
        old_attempt_reusable=False,old_U_endpoint_is_control_for_new_pair=False,
        implementation_status='Existing v2 runtime sources bind the old design; new exact versioned contract, source bindings, controller gate and quality lineage are required before any execution',
        consumed_old_start_scope_reusable=False,new_start_scope_created=False,
        group_operation_stop=dict(after_U32='Compute the unchanged all4-source operation gate immediately. On failure, end the attempt before W initialization; W remains untested, no quality or retry',
            after_W32='Only a complete pair with BOTH unchanged all4-source operation gates and independent artifact readback may enter separately scoped quality',
            maximum_learning_fields=736,maximum_VJPs=64,maximum_updates=64,U_stop_fields=384,U_stop_VJPs=32,U_stop_updates=32),
        manipulation_failure='Intervention insufficient within this scope. Never infer target mismatch, W failure or FM principle failure; do not double again, add steps or weaken thresholds',
        one_scientific_candidate_only=True,no_automatic_dose_search=True,no_new_gain_or_step_grid=True,
        unchanged_runtime_template_bindings=[file_binding(LEARNING),file_binding(QUALITY)],
        actual_updates=0,actual_fields=0,actual_AD=0,optimizer_instances=0,queued_actions=[])
    design['optimizer']['LR_fixed_for_each_scheme']=newrates
    design['interpretation']=dict(
        operation_failure='STOP before quality. For U failure, W is not tested; for W failure, full pair is operationally insufficient. No objective-causal conclusion.',
        W_E9_quality_pass_and_dominate_U='Supports this single normalized finite-budget parameterization on opened support; no convergence, naturalness or unique root-cause proof.',
        both_operation_pass_quality_failure='No joint quality benefit under this finite intervention. Still does not exclude limited optimization, history context or multi-objective tradeoffs.',
        U_quality_pass_W_not='No W incremental support; retain control gains and W regressions.',
        both_quality_pass_without_W_domination='No specific whitening increment even if both improve.',
        scope='Same original supervision for both groups; cannot identify original-objective versus endpoint-supervision causal effect or sufficient training.')
    require(design['tasks']==old['tasks'] and design['training_limits']==old['training_limits']
        and design['physical_assessment']==old['physical_assessment'] and design['operation_gate']==old['operation_gate'],'No budget, endpoint, threshold or quality-gate relaxation')
    for key,value in old['optimizer'].items():
        if key!='LR_fixed_for_each_scheme':require(design['optimizer'][key]==value,'Original Adam/clipping/moment convention')
    bounded_json(OUT/'disabled_learning_design_v1.json',design)
    requirements=dict(schema='c010_common_initial_effect_x2_implementation_requirements_v1',execution_enabled=False,
        exact_design_binding=file_binding(OUT/'disabled_learning_design_v1.json'),
        required_changes=['Versioned load/admit contract bound to this exact design; do not patch or enable old protocols',
            'Keep original VAdam arithmetic; use new fixed rates with fresh independent optimizer states and zero new parameters',
            'Evaluate original operation checks at the completed U32 boundary before entering W, with a distinct incomplete STOP receipt',
            'Do not advertise a stopped U half as a complete 64-update pair or manufacture missing W artifacts',
            'Bind repaired parent loader already verified; do not rerun unchanged loader/optimizer/source tests',
            'New quality template must bind the new disabled learning protocol and actual complete pair, preserving every original score/gate',
            'Only new controller-boundary/provenance logic needs new targeted offline checks; real learning remains a separate explicit start'],
        public_entrypoint=None,new_start_scope_created=False,training_authorized=False,queued_actions=[])
    bounded_json(OUT/'implementation_requirements_v1.json',requirements)
    check(bindings);L.sources(l);Q.sources(q)
    require(time.monotonic()-start<30 and 'torch' not in sys.modules and 'numpy' not in sys.modules
        and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'Scalar-only bounded design preparation')
    print(dict(status=design['status'],common_factor=factor,maximum_required_over_observed=ratio,
        proposed_rates=newrates,proposed_B=newB,actual_updates=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true',required=True);parser.parse_args();prepare()
