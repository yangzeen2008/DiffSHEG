"""Frozen CPU joint-protection specification from saved JSON; no raw arrays.

The two formal gradient completions below are identifiability witnesses only.
They are not derivatives of the actual motion model, nor candidate updates.
"""
from collections import Counter
from decimal import Decimal, localcontext
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require
OUT=ROOT/'logs/c010_joint_local_protection_design_20261026'
FINITE=ROOT/'logs/c010_common_finite_real_20261026T002847Z'
LOCAL=ROOT/'logs/c010_common_saved_costs_v2_20261026'
TEN=ROOT/'logs/c010_common_direction_design_20261026'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
NAMES=('Wayne','Scott','Solomon','Lawrence')


def main():
    started=time.monotonic();bindings=[]
    def small(path):
        path=Path(path);require(path.suffix=='.json' and path.stat().st_size<2<<20,'Small saved JSON only')
        bindings.append(file_binding(path));return read(path)
    local=small(LOCAL/'final_handoff_v1.json'); prior_spec=small(LOCAL/'disabled_next_constraint_spec_v1.json')
    local_result=small(LOCAL/'analysis_result_v1.json')
    handoff=small(FINITE/'final_handoff_v1.json'); actual=small(FINITE/'actual_run/CPU_readback_v1.json')
    inventory=small(TEN/'ten_vector_inventory_and_Gram_v1.json')
    prep=small(ROOT/'logs/c010_common_finite_design_20261026/CPU_preparation_v1.json')
    p=small(FINITE/'enabled_protocol_v1.json')
    require(local['native_regressions']==21 and local['new_model_calls']==0 and handoff['resources_closed']
        and not prior_spec['execution_enabled'] and actual['passed_source_count']==1,'Prior completed evidence and CPU-only scope')
    # The existing10 registry is reused, not rediscovered or recomputed. Hashing
    # these small archived gradients verifies provenance without NPZ loading.
    known={x['name']:x for x in inventory['rows']}
    require(len(known)==10 and all(x['coordinates']==3096 and x['parameter_point']==handoff['source_summary'][0]['decision'].get('parameter_point',p['expected_original_parameter_hash']) for x in known.values()),'Same named3096-coordinate W544 registry')
    for x in known.values():
        require(file_binding(x['binding']['path'])==x['binding'],'Bound existing gradient unchanged; no payload parse')
        bindings.append(x['binding'])
    predictions={x['name']:x['predicted_plus_change'] for x in prep['predicted_plus_changes']}
    require(set(predictions)==set(known) and all(v<0 for v in predictions.values()),'Saved10 actual-displacement projections already certified')
    rows=[]
    for i,s in enumerate(actual['source_results']):
        identity=s['identity']; require(identity==p['cohort'][i]['identity'],'Fixed source order')
        for metric,e in s['decision']['metric_effects'].items():
            name=NAMES[i]+'_'+metric
            require(set(s['metrics'])=={'baseline','plus'},'Only completed candidate pair')
            rows.append(dict(key=name,index=i,identity=identity,kind='range_objective' if metric=='range' else 'core_cost',
                metric=metric,support='complete60 own history; interior48 for jerk',baseline=e['baseline'],plus=e['plus'],
                observed_change=e['change'],finite_allowed_change=-e['tau'] if metric=='range' else e['tau'],
                finite_comparator='strict_less' if metric=='range' else 'less_equal',
                tangent_design='strict_descent' if metric=='range' else 'nonincrease',
                observed_pass=e['change'] < -e['tau'] if metric=='range' else e['change']<=e['tau'],
                gradient_status='KNOWN_COMPLETE' if name in known else 'MISSING_IN_BOUND_REGISTRY',
                gradient_reference=known.get(name),known_projection=predictions.get(name)))
        for a in s['native_rows']:
            start,stop,side=a['start'],a['stop'],a['group']; span=[start,stop]
            name=NAMES[i]+'_'+side+f'_amplitude_error_{start}_{stop}'
            old=NAMES[i]+('_right40_50_amplitude_error' if side=='right_arm' else '_left40_50_amplitude_error') if span==[40,50] else None
            original=a['absolute_GT_errors_radians']; amp=a['amplitude_radians']
            row=dict(key=name,index=i,identity=identity,kind='native_amplitude_cost',side=side,span=span,
                support='full60 ordered pair SO3 RMS' if span==[0,60] else 'within10 ordered pair SO3 RMS',
                baseline=original['baseline'],plus=original['plus'],observed_change=a['plus_error_change'],
                finite_allowed_change=0,finite_comparator='less_equal',tangent_design='nonincrease',
                observed_pass=original['plus']<=original['baseline'],
                target_amplitude_reused=amp['target'],baseline_signed_amplitude_gap=amp['baseline']-amp['target'],
                saved_pair_crosses_absolute_error_kink=(amp['baseline']-amp['target'])*(amp['plus']-amp['target'])<=0,
                gradient_status='KNOWN_COMPLETE' if old in known else 'MISSING_IN_BOUND_REGISTRY',
                gradient_reference=known.get(old),known_projection=predictions.get(old))
            rows.append(row)
    require(len(rows)==len({x['key'] for x in rows})==76,'All original4 times19 acceptance coordinates')
    counts=dict(Counter(x['gradient_status'] for x in rows));bad=[x for x in rows if not x['observed_pass']]
    require(counts=={'KNOWN_COMPLETE':10,'MISSING_IN_BOUND_REGISTRY':66} and len(bad)==24
        and all(x['gradient_status']=='MISSING_IN_BOUND_REGISTRY' for x in bad),'Known10 safe,24 observed violations among66 missing')
    require(sum(x['kind']=='native_amplitude_cost' for x in bad)==21 and sum(x['kind']=='core_cost' for x in bad)==3,'Original gates preserved')
    missing=[x for x in rows if x['gradient_status']=='MISSING_IN_BOUND_REGISTRY']
    representatives=[dict(key='Scott_left_arm_amplitude_error_10_20',reason='Upperarm harm despite beneficial forearm'),
        dict(key='Solomon_right_arm_amplitude_error_40_50',reason='Largest failed native amplitude coordinate, forearm dominated'),
        dict(key='Lawrence_jerk_right_hand',reason='Original whole interior48 jerk,40:50 and50:60 localization only; not a new40:50 metric')]
    # Deterministic information priority within the already observed native
    # failures. This does not shrink the acceptance set or select a repair.
    first=max((x for x in bad if x['kind']=='native_amplitude_cost'),key=lambda x:x['observed_change'])
    require(first['key']=='Solomon_right_arm_amplitude_error_40_50','Declared physical-radian cost priority')
    OUT.mkdir(exist_ok=False)
    bindings += [file_binding(__file__),file_binding(ROOT/'utils/c010_es_owned_process.py')]
    bindings=list({x['path']:x for x in bindings}.values())
    bounded_json(OUT/'frozen_plan_v1.json',dict(inputs=bindings,CPU_seconds=60,output_bytes=8<<20,
        purpose='Specify all original76 acceptance coordinates, scope10 known gradients and information limit; no repeated solver or metric checks.',
        no_raw_NPZ_or_model_load=True,new_target_or_label_reads=0,new_sampling=0,AD=0,updates=0,queued_actions=[]))
    bounded_json(OUT/'constraint_registry_v1.json',dict(status='ORIGINAL76_COORDINATES_WITH_EXACT_KNOWN10_MAPPING',rows=rows,
        counts=counts,observed_violations=24,observed_missing_but_passing=42,
        inventory_scope='Only the bound compatible10-vector registry; not a global absence claim over all historical archives.',
        range_subcells='48 local range cells remain diagnostics only, not added acceptance constraints.',
        representatives=representatives,all_original_gates_unchanged=True))
    with localcontext() as ctx:
        ctx.prec=80
        D=lambda v:Decimal(str(v))
        # Even granting the overly strong assumption secant==derivative for
        # each missing row, both first-order sign-feasible and infeasible
        # completions remain possible. No actual gradient is synthesized.
        a=D(predictions['Wayne_range']);s=D(first['observed_change']);c=s/(-a)
        incompatible_residual=abs((-c)*a-s)
        compatible=[]
        for x in missing:
            si=D(x['observed_change']);bi=abs(si)+Decimal(1)
            require(si-bi<0,'Formal compatible completion strict decrease')
            compatible.append(dict(key=x['key'],hypothetical_projection_on_saved_delta=str(si),
                free_null_component_coefficient=str(bi),hypothetical_projection_on_delta_plus_z=str(si-bi)))
        require(c>0 and incompatible_residual<Decimal('1e-70'),'Incompatible sign witness fits positive projection')
        proof=dict(status='JOINT_TANGENT_FEASIBILITY_UNIDENTIFIED_FROM_SINGLE_SAVED_DIRECTION',
            caution='Formal hypothetical completions only. Saved finite changes are not derivatives. Even granting that stronger assumption does not identify feasibility. This is neither actual-model feasibility nor a finite quality or radius certificate.',
            parameter_coordinates=3096,known_rows=10,additional_delta_orthogonality_rows=1,
            common_nullspace_dimension_lower_bound=3085,
            common_nullspace_argument='There exists nonzero z orthogonal to all10 known gradients and delta, since rank of at most11 rows is<=11<3096. Normalize z to unit norm.',
            compatible_formula='h_i=s_i*delta/(delta dot delta)-b_i*z, b_i=abs(s_i)+1. Then h_i dot delta=s_i, h_i dot(delta+z)=s_i-b_i<0, while all known g_k dot(delta+z)=g_k dot delta<0.',
            compatible_witness_scalars=compatible,
            incompatible_formula='Set only the failed zero-tolerance amplitude row h=-c*g_Wayne_range. It matches its positive saved projection but any strict Wayne_range descent forces h dot d>0. Other missing rows can have arbitrary compatible projections.',
            incompatible_row=first['key'],known_row='Wayne_range',known_projection=str(a),failed_projection=str(s),
            positive_c=str(c),projection_residual=str(incompatible_residual),
            cone_model='Homogeneous tangent signs only; no trust radius, norm, curvature, finite tau or model-integrability assertion.',
            single_ray_model='Under secant-linear extrapolation only, positive scaling preserves21 zero-tolerance amplitude failures; negative scaling reverses known range descent; zero has no range gain. No empirical radius scan or actual all-radius impossibility claim.')
    bounded_json(OUT/'information_limit_v1.json',proof)
    bounded_json(OUT/'joint_protection_spec_v1.json',dict(status='JOINT_PROTECTION_SPEC_COMPLETE_NOT_FEASIBILITY_CERTIFIED',
        reference='Original immutable W544,3096 named V_DC/V_AC coordinates,4 fixed exposed TRAIN sources and seeds,complete own histories.',
        objectives='Strict range decrease for each source; keep each original finite gate without pooling.',
        protected_costs='4 core costs and14 native amplitude costs per source, including all full60 and six10frame blocks.',
        tangent_design='g_range dot d<0 per source; g_cost dot d<=0 as conservative no-regression design. These signs alone do not certify finite gates.',
        coefficient_meaning='Any positive row normalization only conditions a constraint solver; it is not a chosen training-loss weight.',
        missing='66 complete normals absent from the bound registry; one finite response per row is not enough to fit them.',
        absolute_error_handling='Saved56 baseline amplitude gaps are nonzero and no saved pair crosses target amplitude. Any future direction must still retain original abs definition and finite kink check.',
        unknown_constraints_policy='Never zero-fill or mark known-safe from one passing output; no guessed Gram rows, no automatic full66/24 derivative expansion.',
        forbid=['New training or optimizer','Inference reference-history contamination','Joint masks or global AC scaling','New tolerances or three-case-only acceptance','Repeated10 gradients or common-range solving'],
        representatives=representatives,parameter_point_created=False,new_direction_selected=False,quality_STOP_unchanged=True))
    bounded_json(OUT/'disabled_next_single_cost_information_v1.json',dict(status='ONE_MISSING_COST_INFORMATION_PRIORITY_ONLY_NOT_EXECUTABLE',
        execution_enabled=False,execution_ready=False,scope_created=False,entrypoint=None,
        selected_coordinate=first['key'],identity=first['identity'],side=first['side'],span=first['span'],
        observable='Original whole-right-arm40:50 absolute GT amplitude error, not per-forearm or new temporal metric.',
        priority_rule='Largest already observed failing native amplitude delta in physical radians. Exploratory TRAIN information priority, not information-gain optimality or validation selection.',
        would_need='One complete same-W5443096-coordinate parameter normal for this cost, with original complete own history. No evaluation or training authorized by this JSON.',
        would_answer='Is this one dominant new native cost tangent-compatible with all10 existing normals? Failure or success applies only to that11-row subset, not all76 coordinates.',
        existing10_reused_without_new_derivatives=True,do_not_expand_all24_or66=True,
        remaining_missing_after_one=65,new_sampling_authorized=False,new_AD_authorized=False,training_authorized=False,queued_actions=[]))
    for b in bindings:require(file_binding(b['path'])==b,'Preserve all saved inputs')
    require(time.monotonic()-started<60 and 'numpy' not in sys.modules and 'torch' not in sys.modules,'JSON CPU only; no raw arrays or model imports')
    result=dict(status='CPU_JOINT_PROTECTION76_KNOWN10_MISSING66_INFORMATION_LIMIT_AND_SINGLE_PRIORITY_COMPLETE',
        original_coordinates=76,known_complete_gradients=10,missing_in_bound_registry=66,
        observed_missing_failures=24,observed_missing_passes=42,known10_actual_decreases=10,
        first_information_priority=first['key'],full_joint_feasibility='NOT_IDENTIFIED',
        new_model_calls=0,new_sampling=0,AD=0,new_parameter_VJPs=0,updates=0,new_target_or_label_reads=0,new_array_payload_reads=0,
        parameter_points_created=0,new_directions_selected=0,training_admitted=False,
        CPU_seconds=time.monotonic()-started,plan_binding=file_binding(OUT/'frozen_plan_v1.json'),
        output_bindings=[file_binding(OUT/x) for x in ('constraint_registry_v1.json','information_limit_v1.json','joint_protection_spec_v1.json','disabled_next_single_cost_information_v1.json')],queued_actions=[])
    bounded_json(OUT/'CPU_result_v1.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
