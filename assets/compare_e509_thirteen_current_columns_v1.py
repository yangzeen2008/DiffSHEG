"""Admit measured direction03 and extend the exact E507 thirteen-side proof."""
from pathlib import Path
from fractions import Fraction as F
import copy,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e509_same_point_direction03_v1 as p
from assets.finalize_e431_screen23_v1 import closed
PROOF='logs/e507_twelve_current_column_feasibility_20261020'
OLD='logs/e506_same_point_direction16_20261020'
INDICES=[6,21,9,20,1,13,2,10,4,22,0,16,3]


def bound(b):p.require(p.c.snapshot(b['path'])['binding']==b,'Original measured input '+b['path'])


def rank(rows):
    a=[r[:] for r in rows];r=0
    for j in range(len(a[0])):
        k=next((k for k in range(r,len(a)) if a[k][j]),None)
        if k is None:continue
        a[r],a[k]=a[k],a[r];pivot=a[r][j]
        a[r]=[x/pivot for x in a[r]]
        for i in range(r+1,len(a)):
            ratio=a[i][j];a[i]=[x-ratio*y for x,y in zip(a[i],a[r])]
        r+=1
        if r==len(a):break
    return r


def main():
    p.c.framework_free();scope=p.read(PROOF+'/next_CPU_existing_direction_preparation_scope_v1.json')
    for k in ('certificate_binding','selection_binding','current_twelve_column_registry_binding'):bound(scope[k])
    prior=p.read(scope['current_twelve_column_registry_binding']['path']);cert=p.read(scope['certificate_binding']['path'])
    admitted=p.load('independent_actual_current_point_response_readback_v1.json')
    p.require(admitted['current_direction_admitted'] and not admitted['actual_point_passed'],'Only independently admitted real3')
    cpu=p.load('CPU_review_v1.json');gpu=p.load('GPU_worker_result_v1.json')
    old_cpu=p.read(OLD+'/CPU_review_v1.json');old_gpu=p.read(OLD+'/GPU_worker_result_v1.json')
    inputs=[scope['certificate_binding'],scope['selection_binding'],scope['current_twelve_column_registry_binding']]
    for b in (cpu['details_binding'],old_cpu['details_binding'],gpu['construction_binding'],gpu['direction_binding'],old_gpu['construction_binding']):
        bound(b);inputs.append(b)
    p.require(p.read(gpu['construction_binding']['path'])==p.read(old_gpu['construction_binding']['path'])
                and gpu['temporary_point_hash']==old_gpu['temporary_point_hash']==prior['point']['temporary_point_hash'], 'Exact same E470 point for all thirteen')
    direction=p.read(gpu['direction_binding']['path'])
    p.require(direction['existing_direction_index']==3 and direction['sign']==1 and direction['raw_normalization_sign']==1
                and direction['full_SHA_verified'] and gpu['source_probe_restored'],'Actual original3 sign and complete material hash')
    for phase in ('GPU','CPU'):
        out=p.load(phase+'_owned_phase_outcome_v1.json')
        p.require(not out['errors'] and closed(out['owned_cleanup']),'Real3 native phases closed')
    data=p.read(cpu['details_binding']['path']);old=p.read(old_cpu['details_binding']['path'])
    for key,n in (('native_rows',173),('primitive_rows',5985),('physical_sides',11970),('OR_alternatives',13680)):
        p.require(len(data[key])==len(old[key])==n,'Full current guard coverage '+key)
    nplus=[];nminus=[];native=[];primitive=[];failed=[]
    for i,(row,prev) in enumerate(zip(data['native_rows'],old['native_rows'])):
        p.require(all(row[k]==prev[k] for k in ('metric','current_E470_value','original_cap','current_passed'))
                    and row['metric']==prior['native_metric_order'][i],'All173 current values and caps')
        p.require({k:v for k,v in row['branch'].items() if k!='energy_slope'}=={k:v for k,v in prev['branch'].items() if k!='energy_slope'},'Current native branches')
        plus=prior['native_plus_response_rows'][i]+[row['plus_derivative']]
        minus=prior['native_minus_response_rows'][i]+[row['minus_derivative']]
        nplus.append(plus);nminus.append(minus)
        native.append(dict(metric=row['metric'],current_value=row['current_E470_value'],original_cap=row['original_cap'],
            current_passed=row['current_passed'],existing_direction_indices=INDICES,plus_derivatives=plus,minus_derivatives=minus,
            old_E346_direction03_plus=row['old_E346_plus'],current03_minus_old=row['current_minus_old']))
    for i,(row,prev) in enumerate(zip(data['primitive_rows'],old['primitive_rows'])):
        p.require(all(row[k]==prev[k] for k in ('index','key','value')) and row['key']==prior['primitive_order'][i],'All5985 current primitive bases')
        primitive.append(prior['primitive_plus_response_rows'][i]+[row['plus_derivative']])
    for row,prev in zip(data['physical_sides'],old['physical_sides']):
        p.require(all(row[k]==prev[k] for k in ('original_side_index','key','current_exact_slack','failed')),'All11970 original sides unchanged')
        if row['failed']:
            side=row['original_side_index'];sign=1 if side%2 else -1
            failed.append(dict(original_side_index=side,key=row['key'],current_exact_slack=row['current_exact_slack'],
                existing_direction_indices=INDICES,plus_slack_derivatives=[sign*x for x in primitive[side//2]]))
    p.require(len(failed)==11 and data['OR_groups']==old['OR_groups'] and len(data['OR_groups'])==7,'All failed sides and seven OR groups retained')
    for row,prev in zip(data['OR_alternatives'],old['OR_alternatives']):
        p.require(all(row[k]==prev[k] for k in ('primitive_index','metric','exact_slack','satisfied')),'All13680 OR base decisions unchanged')
    point=copy.deepcopy(prior['point']);point.pop('remaining11_old_columns_are_not_current_columns',None)
    point.update(existing_direction_indices=INDICES,current_column_count=13,remaining10_old_columns_are_not_current_columns=True)
    registry=p.save('admitted_same_E470_current_columns06_21_09_20_01_13_02_10_04_22_00_16_03_v1.json',dict(
        status='THIRTEEN_ACTUAL_SAME_POINT_CURRENT_COLUMNS_NO_MIXED_ANCHOR_MATRIX',point=point,input_bindings=inputs,
        native_metric_order=prior['native_metric_order'],native_plus_response_rows=nplus,native_minus_response_rows=nminus,
        primitive_order=prior['primitive_order'],primitive_plus_response_rows=primitive,
        new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    nb=p.save('all173_thirteen_current_column_responses_v1.json',dict(point=point,rows=native))
    fb=p.save('all11_failed_sides_thirteen_current_columns_v1.json',dict(point=point,rows=failed))
    ids=cert['selected_original_side_indices'];weights=[F(x) for x in cert['exact_nonnegative_multipliers']]
    matrix=[[(1 if side%2 else -1)*F(x) for x in primitive[side//2]] for side in ids]
    responses=[sum(w*row[j] for w,row in zip(weights,matrix)) for j in range(13)]
    base=sum(w*F(data['physical_sides'][side]['current_exact_slack']) for w,side in zip(weights,ids))
    p.require(responses[:12]==[F(0)]*12 and base==F(cert['exact_weighted_base_slack'])<0,'Exact twelve-column proof remains preserved')
    selected_rank=rank(matrix);still=responses[12]==0
    extension=p.save('original_thirteen_side_certificate_direction03_extension_v1.json',dict(
        status='EXACT_OLD_FULL_SYSTEM_PROOF_EXTENSION_ONLY_NO_NEW_FEASIBILITY_SOLVE',
        certificate_binding=scope['certificate_binding'],registry_binding=registry,
        original_side_indices=ids,exact_weighted_slack_derivatives=[str(x) for x in responses],
        selected_current_direction03_weighted_slack_slope=float(responses[12]),exact_weighted_base_slack=str(base),
        selected_thirteen_row_rank=selected_rank,old_certificate_still_annihilates_all_thirteen_columns=still,
        all_original_guards_joint_feasibility_evaluated=False,finite_step_safety_evaluated=False,
        full23_current_response_available=False,parameter_VJP_adjoint_consistency_measured=False,
        no_correction_coefficients_or_step_selected=True,new_solver_calls=0,optimizer_updates=0))
    p.save('thirteen_current_columns_comparison_result_v1.json',dict(
        status='COMPLETE_THIRTEEN_CURRENT_COLUMNS_AND_ORIGINAL_FULL_SYSTEM_PROOF_EXTENSION',
        registry_binding=registry,native_comparison_binding=nb,failed_side_comparison_binding=fb,
        certificate_extension_binding=extension,current_existing_direction_indices=INDICES,
        current03_weighted_slack_slope=float(responses[12]),selected_thirteen_row_rank=selected_rank,
        old_certificate_still_proves_thirteen_column_infeasibility=still,
        same_point_quality='163/173_UNCHANGED_REJECTED',new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    p.save('next_CPU_thirteen_current_column_feasibility_scope_v1.json',dict(
        status='CPU_ANALYZE_THIRTEEN_MEASURED_CURRENT_COLUMNS_ALL_ORIGINAL_GUARDS',input_bindings=inputs+[registry,extension],
        scope='CPU-only original-bound joint analysis of the measured thirteen-column E470 model; no mixed old-anchor columns, bound relaxation, new parameter point, training or GPU. A nonzero extension of one old proof is not joint feasibility.',
        current_existing_direction_indices=INDICES,new_parameter_points=0,new_GPU_calls=0))
    print(json.dumps(dict(status='PASS_E509_THIRTEEN_CURRENT_COLUMNS',rank=selected_rank,
        current03_proof_response=float(responses[12]),old_certificate_still_valid=still)))


if __name__=='__main__':main()
