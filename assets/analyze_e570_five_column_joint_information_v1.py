"""Extend the immutable four-column contract with one admitted response column."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from itertools import permutations
from collections import Counter
import copy,json,os,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e535_saved_two_case_direction00_v1 as e
NS='logs/e570_five_column_joint_information_20261020'
PREV='logs/e569_retained_Scott_two_case_response_20261020'
SOURCE='assets/analyze_e570_five_column_joint_information_v1.py'
PROOF='logs/e563_four_column_necessary_obstruction_20261020/exact_necessary_conjunction_obstruction_v1.json'
ZERO=dict(new_GPU_calls=0,new_AD_calls=0,new_solver_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0)


def save(name,value):
    e.budget();raw=(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode('utf8')
    e.require(len(raw)<32<<20,'Bounded JSON artifact')
    with (ROOT/NS/name).open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    return e.binding(NS+'/'+name)


def determinant5(matrix):
    total=F(0)
    for order in permutations(range(5)):
        term=F((-1)**sum(order[i]>order[j] for i in range(5) for j in range(i+1,5)))
        for i in range(5):term*=matrix[i][order[i]]
        total+=term
    return total


def counts(rows,sign=1):
    result=Counter()
    for row in rows:
        s=F(row['constant_exact']);d=sign*F(row['slack_derivatives_exact'][4])
        state='failed' if s<0 else 'boundary' if s==0 else 'positive_slack'
        result[state+('/improves' if d>0 else '/erodes' if d<0 else '/unchanged')]+=1
    return dict(result)


def main():
    def audit(event,args):
        e.require(event not in ('subprocess.Popen','socket.__new__'),'No analysis children/network/solver')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            e.require(Path(os.fsdecode(args[0])).suffix.lower() not in ('.bin','.npz','.npy','.tar','.pt','.pth'),'Saved JSON/source only')
    sys.addaudithook(audit)
    sp=PREV+'/next_CPU_retained_response_information_or_stop_scope_v1.json';scope=e.read(sp)
    inputs=[e.binding(sp),e.binding(SOURCE),e.binding(PREV+'/post_delivery_check_v1.json')]+scope['input_bindings']
    plan=e.read(PREV+'/execution_plan_v1.json');proof=e.read(PROOF);old=e.read(proof['contract_binding']['path'])
    joint=e.read(plan['joint_contract_binding']['path']);registry=e.read(PREV+'/saved_five_column_two_case_response_registry_v1.json')
    rules=e.read(plan['response_numeric_binding']['path']);measured=e.read(PREV+'/actual_retained_Scott_response_information_v1.json')
    inputs += [e.binding(PROOF),proof['contract_binding'],plan['joint_contract_binding'],plan['response_numeric_binding']]
    for b in inputs:e.check(b)
    receipt=e.read(PREV+'/post_delivery_check_v1.json');outcome=e.read(PREV+'/actual_outcome_v1.json')
    e.require(receipt['actual_execution_complete'] and receipt['all_attempted_resources_closed'] and not outcome['errors'] and outcome['new_JVPs_completed']==2,'Actually admitted complete two-case response')
    e.require(measured['reuse_branch_has_resolved_target_response'] and old['fixed_point_state_hash']==registry['fixed_point_state_hash']==joint['fixed_diagnostic_point_state_hash'],'Resolved new target response at same E521')
    rows=copy.deepcopy(old['conjunction_rows']);groups=copy.deepcopy(old['OR_groups']);aliases=copy.deepcopy(old['canonical_aliases'])
    responses=[];summaries=[];labels=None;local=[]
    for ci,(case,entry) in enumerate(zip(joint['cases'],registry['cases'])):
        e.require(case['case_id']==entry['case_id'] and case['scientific_tolerance']==0 and len(entry['columns'])==5,'Original two cases, zero scientific tolerance, five measured columns')
        names=[x['column'] for x in entry['columns']]
        if labels is None:labels=names
        e.require(names==labels and names[:4]==old['columns'],'Same four old coordinate identities plus one new measured column')
        binding=entry['columns'][4]['response_binding'];e.check(binding);inputs.append(binding);r=e.read(binding['path']);responses.append(r)
        e.require(r['case_id']==case['case_id'] and r['actual_case_decision']['passed_native173']==(173,75)[ci],'Original own case decisions unchanged')
        native={x['metric']:x for x in r['native_rows']};guards={x['metric']:x for x in case['native173']}
        e.require(len(native)==173 and set(native)==set(guards) and len(r['primitive_rows'])==5985 and len(r['physical_sides'])==11970 and len(r['OR_alternatives'])==13680,'Complete original response topology')
        own=[x for x in rows if x['case_index']==ci]
        for pos,row in enumerate(own):
            if pos%128==0:e.budget()
            kind=row['kind']
            if kind in ('native','stricter_local'):
                source=native[row['metric']];slope=-F(source['plus_derivative']);value=F(source['value'])
                cap=guards[row['metric']]['cap'] if kind=='native' else row['original_local_cap'];slack=F(cap)-value
                e.require(source['cap']==guards[row['metric']]['cap'] and source['passed']==(source['value']<=source['cap']),'Own original native decision')
                branch={k:v for k,v in source['branch'].items() if k!='energy_slope'}
                if kind=='native':e.require(branch==row['current_branch'] and not branch.get('at_abs_kink',False) and branch.get('unique_active',True),'Same smooth current branch')
            else:
                i=row['primitive_index'];source=r['primitive_rows'][i];value=F(source['value']);slope=F(source['plus_derivative'])
                e.require(source['index']==i and source['key']==case['physical_primitives'][i]['key'],'Original physical identity')
                if kind=='floor':slack=value-F(row['original_floor']['required_raw_floor'])
                else:
                    upper=row['original_side_index']%2==0;primitive=case['physical_primitives'][i]
                    slack=F(Decimal(primitive['upper_exact']))-value if upper else value-F(Decimal(primitive['lower_exact']))
                    if upper:slope=-slope
                    side=r['physical_sides'][row['original_side_index']]
                    e.require(F(side['current_exact_slack'])==slack and F(side['plus_slack_derivative'])==slope and F(side['minus_slack_derivative'])==-slope,'Original physical signed slack and derivative')
            e.screened(source['plus_derivative'],source['independent_plus'],rules)
            e.require(source['minus_derivative']==-source['plus_derivative'] and F(row['constant_exact'])==slack and len(row['slack_derivatives_exact'])==4,'Original constant and exact observed branch antisymmetry')
            row['slack_derivatives_exact'].append(str(slope))
            if kind=='stricter_local':local.append(row)
        own_groups=[g for g in groups if g['case_index']==ci];position=0
        for saved,original in zip(own_groups,case['OR7']):
            e.require(saved['metric']==original['metric'] and saved['original_operator']==original['operator'] and not saved['witness_selected'],'Original full OR group')
            e.require([x['primitive_index'] for x in saved['alternatives']]==original['candidate_primitive_indices'],'Original OR alternatives order')
            le=original['operator']=='some_cell_le';bound=F(Decimal(original['bound_exact']))
            for alt in saved['alternatives']:
                primitive=r['primitive_rows'][alt['primitive_index']];slack=bound-F(primitive['value']) if le else F(primitive['value'])-bound
                slope=(-1 if le else 1)*F(primitive['plus_derivative']);actual=r['OR_alternatives'][position];position+=1
                e.require(F(alt['constant_exact'])==slack and actual['metric']==original['metric'] and actual['primitive_index']==alt['primitive_index']
                    and F(actual['exact_slack'])==slack and F(actual['plus_slack_derivative'])==slope and F(actual['minus_slack_derivative'])==-slope,'Every original OR alternative and signed response')
                alt['slack_derivatives_exact'].append(str(slope))
        e.require(position==13680,'All OR alternatives retained')
        per_kind={kind:[x for x in own if x['kind']==kind] for kind in ('native','physical','floor','stricter_local')}
        failures=dict(Counter(x['kind'] for x in own if F(x['constant_exact'])<0));e.require(failures==({'native':98,'physical':100,'floor':1} if ci else {}),'Original exact failure inventory')
        summaries.append(dict(case_id=case['case_id'],baseline_native_passed=(173,75)[ci],conjunction_rows=len(own),negative_constants_by_kind=failures,
            formal_positive_orientation_counts={k:counts(v,1) for k,v in per_kind.items()},formal_negative_orientation_counts={k:counts(v,-1) for k,v in per_kind.items()},
            positive_ray_unrepairable_failed_rows=[x['row_id'] for x in own if F(x['constant_exact'])<0 and F(x['slack_derivatives_exact'][4])<=0],
            negative_ray_unrepairable_failed_rows=[x['row_id'] for x in own if F(x['constant_exact'])<0 and F(x['slack_derivatives_exact'][4])>=0],
            neither_orientation_is_selected=True,finite_step_or_quality_not_tested=True))
    e.require(len(rows)==27168 and len(aliases)==84 and len(groups)==14 and sum(len(g['alternatives']) for g in groups)==27360 and len(local)==2,'All full joint obligations')
    lookup={r['row_id']:r for r in rows};support=[lookup[k] for k in proof['row_ids']];weights=list(map(F,proof['proof_weights_exact']))
    for prior,current in zip(proof['support_rows'],support):
        e.require(prior['constant_exact']==current['constant_exact'] and prior['slack_derivatives_exact']==current['slack_derivatives_exact'][:4],'Original exact four-column proof rows unchanged')
    residuals=[sum((w*F(r['slack_derivatives_exact'][j]) for w,r in zip(weights,support)),F(0)) for j in range(5)]
    constant=sum((w*F(r['constant_exact']) for w,r in zip(weights,support)),F(0));det=determinant5([list(map(F,r['slack_derivatives_exact'])) for r in support])
    e.require(residuals[:4]==[F(0)]*4 and residuals[4]==F(measured['mixed5_combined']['exact_proof_projection'])!=0 and str(constant)==proof['weighted_constant_exact'] and det!=0,'Old proof no longer annihilates new column; saved five-response rank5 witness')
    e.require(summaries[1]['positive_ray_unrepairable_failed_rows'] and summaries[1]['negative_ray_unrepairable_failed_rows'],'Neither single-column formal orientation repairs all failed obligations')
    (ROOT/NS).mkdir(exist_ok=False)
    bank=save('exact_five_column_full_first_order_contract_v1.json',dict(schema='E570_TWO_CASE_FIVE_MEASURED_COLUMN_LOCAL_MODEL_V1',fixed_point_state_hash=registry['fixed_point_state_hash'],columns=labels,
        coordinate_meaning='Abstract measured-direction coordinates; no correction values fitted or selected.',row_convention='constant + sum_j(slack_derivative_j*abstract_coordinate_j) >= 0',
        conjunction_rows=rows,canonical_aliases=aliases,OR_groups=groups,full_formula='AND(all conjunction rows) AND AND_over_groups(OR(all original alternatives))',
        scientific_tolerance=0,no_OR_witness_selected=True,current_native_branches_only=True,finite_step_branch_stability_unknown=True,true_network_derivative_error_not_certified=True,
        obligations_overlap_and_are_not_independent_samples=True))
    review=save('five_column_joint_information_review_v1.json',dict(status='COMPLETE_E570_SAVED_FIVE_COLUMN_JOINT_INFORMATION',exact_contract_binding=bank,old_exact_contract_binding=proof['contract_binding'],
        case_summaries=summaries,all_stricter_local_rows=local,original_old_native4_case_and_joint_adjoints=measured['old_native4_case_adjoints']+[measured['old_native4_combined_adjoint']],
        original_mixed5_cases_and_joint=measured['mixed5_cases']+[measured['mixed5_combined']],
        old_exact_proof_projection=dict(original_proof_binding=e.binding(PROOF),support_rows=support,exact_weights=proof['proof_weights_exact'],exact_residuals=list(map(str,residuals)),
            new_column_projection_float=float(residuals[4]),exact_weighted_constant=str(constant),saved_five_row_determinant_exact=str(det),saved_five_row_determinant_float=float(det),
            saved_response_rank_five=True,old_four_column_obstruction_still_valid=True,old_proof_does_not_exclude_five_column_model=True,joint_feasibility_not_implied=True),
        positive_new_column_joint_mixed_violation_increases=True,negative_orientation_still_cannot_repair_all_failed_rows=True,joint_feasibility='NOT_SOLVED',
        finite_quality_unchanged=True,parameter_coefficients_selected=False,**ZERO))
    protocol=save('next_one_CPU_five_column_obstruction_design_v1.json',dict(status='DESIGNED_NOT_EXECUTED',exact_contract_binding=bank,review_binding=review,
        purpose='Check whether the full27168 necessary AND rows already contradict each other in the five measured columns before buying more GPU information.',
        maximum_solver_calls=1,solver_seconds=20,owner_seconds=120,worker_RSS_bytes=2<<30,
        discovery_variables='Nonnegative proof multipliers only, never correction direction coordinates.',
        discovery_equalities='All five weighted saved derivative columns zero; proof multipliers sum one.',
        discovery_objective='Minimize weighted current slack with fixed positive numerical row/column scaling only.',
        exact_admission='At most6 proposed support rows; independent exact original unscaled multiplier equations. All weights nonnegative and sum exactly1, all5 residuals exactly0, weighted original constant strictly negative. Reject nonunique/inconsistent/oversized support.',
        OR_handling='Keep all14 groups/27360 alternatives. Exact necessary AND contradiction excludes every OR extension only in this frozen local model; otherwise UNDECIDED.',
        numerical_failure='No exact negative certificate, error or budget => UNDECIDED, no fallback/retry and no feasibility claim.',
        execution_preparation='Bind actual isolated CPU worker, installed solver/version, real120s shared STOP/deadline and original process/Job/physical handle cleanup before one call.',
        no_parameter_coefficient_fitting=True,no_step_selection=True,no_new_model_calls=True,scientific_tolerance=0,network_error_or_finite_step_or_full_parameter_claim=False,new_solver_calls=0,automatic_retries=0))
    next_scope=save('next_CPU_five_column_proof_execution_scope_v1.json',dict(status='CPU_ONLY_PREPARE_AND_IF_PREFLIGHT_PASSES_EXECUTE_ONE_PROOF_CHECK',
        input_bindings=[bank,review,protocol]+inputs,
        scope='CPU-only implement/preflight one isolated owned multiplier discovery and exact up-to6-row five-column validator. If preflight passes execute at most one bounded proof-only necessary-conjunction discovery, then independent exact readback. No correction coefficients, parameter direction/point, step, GPU/AD, training, extra case, retry/fallback or automatic gradient batch. All original OR alternatives retained; only exact frozen local-model obstruction or UNDECIDED may be reported.',
        maximum_solver_calls=1,new_GPU_calls=0,new_parameter_directions=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,automatic_retries=0))
    for b in inputs:e.check(b)
    save('CPU_completion_v1.json',dict(status='COMPLETE_E570_FIVE_COLUMN_JOINT_INFORMATION_AND_DESIGN',input_bindings=inputs,contract_binding=bank,review_binding=review,protocol_binding=protocol,next_scope_binding=next_scope,
        CPU_seconds=time.monotonic()-e.BEGAN,CPU_peak_RSS_bytes=e.PEAK,framework_imported=False,parameter_material_read=False,**ZERO))
    print(json.dumps(dict(status='COMPLETE_E570_CPU_INFORMATION',saved_response_rank=5,AND_rows=27168,OR_alternatives=27360,old_proof_new_projection=float(residuals[4]),new_GPU_calls=0,new_solver_calls=0)))


if __name__=='__main__':main()
