"""Independent primitive-error reserves and future proof-only protocol audit."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import ast,copy,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e517_empirical_reserve_protocol_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_preparation_plan_v1.json');result=p.read(p.NS+'/CPU_preparation_result_v1.json')
    for b in plan['input_bindings']:p.verify(b)
    for key in ('side_reserve_binding','OR_reserve_binding'):p.verify(result[key])
    sides=p.read(result['side_reserve_binding']['path']);ors=p.read(result['OR_reserve_binding']['path'])
    original=p.read(plan['original_execution_plan_binding']['path']);model=p.read(plan['model_binding']['path'])
    base=p.read(original['E470_details_binding']['path']);actual=p.read(plan['actual_details_binding']['path'])
    registry=p.read(original['current_registry_binding']['path']);contract=p.read(original['correction_coefficient_binding']['path'])
    a=[F(x) for x in contract['exact_serialized_coefficients']];errors=[];predictions=[];old_failed=[];positive=0
    for i,definition in enumerate(model['primitive_rows']):
        b=F(base['all5985_actual_values'][i]['value']);v=F(actual['all5985_actual_values'][i]['value'])
        d=[F(g) for g in registry['primitive_plus_response_rows'][i]];pv=b+sum(g*x for g,x in zip(d,a))
        error=v-pv;errors.append(error);predictions.append(pv)
        for offset,orientation,name in ((0,-1,'upper_exact'),(1,1,'lower_exact')):
            side=2*i+offset;row=sides['rows'][side];bound=F(Decimal(definition[name]))
            s0=orientation*(b-bound);sp=orientation*(pv-bound);s1=orientation*(v-bound)
            reserve=max(F(0),-orientation*error);old=sp-reserve
            p.c.require(row['original_side_index']==side and row['primitive_index']==i and row['key']==definition['key']
                        and F(row['exact_empirical_reserve'])==reserve
                        and F(row['exact_original_base_slack'])==s0 and F(row['exact_reserved_base_slack'])==s0-reserve
                        and F(row['exact_existing_fixed_witness_reserved_slack'])==old==min(sp,s1),
                        'Independent primitive-error sign produces unchanged exact original-side reserve')
            scale=F(max(1.0,abs(float(s0)),max(abs(float(g)) for g in d)))
            p.c.require(F(row['exact_original_row_scale'])==scale,'Original row scale retained, not changed by reserve')
            positive+=reserve>0
            if old<0:old_failed.append(side)
    p.c.require(len(sides['rows'])==11970 and positive==result['positive_side_reserve_count']==5985
                and old_failed==[19,25,228,262],'Complete original coverage, positive-reserve count and old fixed point replay')
    cursor=0;group_checks=[]
    for j,g in enumerate(model['existential_obligations']):
        bound=F(Decimal(g['bound_exact']));le=g['operator']=='some_cell_le';good=0
        for i in g['candidate_primitive_indices']:
            row=ors['alternatives'][cursor];cursor+=1
            b=F(base['all5985_actual_values'][i]['value']);v=F(actual['all5985_actual_values'][i]['value'])
            s0=bound-b if le else b-bound;sp=bound-predictions[i] if le else predictions[i]-bound
            s1=bound-v if le else v-bound;reserve=max(F(0),errors[i] if le else -errors[i]);old=sp-reserve
            p.c.require(row['group_index']==j and row['primitive_index']==i
                        and F(row['exact_empirical_reserve'])==reserve
                        and F(row['exact_original_base_slack'])==s0 and F(row['exact_reserved_base_slack'])==s0-reserve
                        and F(row['exact_existing_fixed_witness_reserved_slack'])==old==min(sp,s1),
                        'Every OR alternative independently keeps its own observed reserve')
            good+=old>=0
        p.c.require(ors['groups'][j]['metric']==g['metric'] and ors['groups'][j]['existing_fixed_witness_reserved_satisfying_count']==good,
                    'No future OR witness selection; old fixed point conjunction of predicted and actual alternatives counted')
        group_checks.append(dict(metric=g['metric'],satisfying_count=good,passed=good>0))
    p.c.require(cursor==13680 and len(group_checks)==7 and all(g['passed'] for g in group_checks),'All OR groups and13680 alternatives retained')
    future=(ROOT/p.FUTURE).read_bytes();tree=ast.parse(future)
    call=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='linprog']
    p.c.require(len(call)==1 and all(any(n is x for x in ast.walk(next(f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=='worker'))) for n in call),
                'Exactly one future numerical proof call, only inside explicitly launched worker')
    text=future.decode('utf8')
    p.c.require('parameter_coordinate_variables=0' in text and 'wb<0 and wo>0' in text
                and 'original_model_infeasibility_claim=False' in text and 'actual_network_infeasibility_claim=False' in text
                and "elif sys.argv[1:]==['--run']" in text,
                'Future proof separates empirical tightening, original model, real network and explicit invocation')
    prepared=p.read(p.NS+'/prepared_one_reserve_screen_plan_v1.json')
    p.c.require(prepared['protocol']['maximum_calls']==1 and prepared['CPU_worker_seconds']==90
                and prepared['CPU_owner_seconds']==110 and prepared['CPU_RSS_cap_bytes']==1<<30
                and not prepared['empirical_reserve_is_certified_error_bound'] and prepared['scientific_bounds_unchanged'],
                'Fixed bounded future screen only, no current optimizer call')
    # Reuse and rehash the pinned runtime from the original thirteen-column LP.
    original_lp='logs/e510_thirteen_current_column_feasibility_20261020/CPU_plan_v1.json'
    runtime=[b for b in p.read(original_lp)['input_bindings'] if b['path'].startswith('.venv/') or b['path']=='assets/worker_platform_cache_e390_v1.py']
    p.c.require(len(runtime)==5,'Original exact SciPy version/linprog/HiGHS/platform runtime bindings')
    for b in runtime:p.verify(b)
    admitted=copy.deepcopy(prepared)
    admitted['input_bindings']+=runtime+[p.c.snapshot(original_lp)['binding'],p.c.snapshot('assets/audit_e517_empirical_reserve_protocol_v1.py')['binding']]
    admitted_binding=p.save('independently_admitted_one_reserve_screen_plan_v1.json',admitted)
    out=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    p.c.require(not out['errors'] and out['resources_closed'] and p.closed(out['owned_cleanup']),'Original CPU preparation resources closed')
    proc=out['owned_cleanup']['popen_close']['original_process']
    fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    audit=p.save('independent_empirical_reserve_preflight_v1.json',dict(
        status='PASS_INDEPENDENT_ALL_SIDE_OR_RESERVES_AND_CONDITIONAL_PROOF_PROTOCOL',ready_for_one_CPU_screen=True,
        original_conjunctive_sides=11970,positive_side_reserves=positive,OR_alternatives=13680,OR_groups=group_checks,
        old_fixed_witness_reserved_failed_sides=old_failed,full_residual_used_once_no_double_square=True,
        original_scientific_bounds_unchanged=True,original_row_scaling_preserved=True,
        E470_columns_not_E515_derivatives=True,empirical_reserve_is_certified_error_bound=False,
        original_model_remains_known_affine_feasible=True,future_negative_result_only_conditional=True,
        prepared_plan_binding=admitted_binding,original_CPU_exit_fact=fact,runtime_bindings=runtime,
        original_sources_model_trainer_manuscript_and_fixed_inputs_preserved=True,
        actual_quality='169/173_UNCHANGED_NOT_FULLY_ACCEPTED',new_solver_calls=0,new_GPU_calls=0,new_parameter_points=0,optimizer_updates=0))
    p.save('next_one_CPU_empirical_reserve_screen_scope_v1.json',dict(
        status='READY_ONE_BOUNDED_CONDITIONAL_CPU_SCREEN_NO_NEW_POINT',
        input_bindings=[admitted_binding,audit,result['side_reserve_binding'],result['OR_reserve_binding'],prepared['source_binding']]+runtime,
        prepared_plan_binding=admitted_binding,independent_preflight_binding=audit,
        scope='Execute one prepared conditional empirical-reserve proof-multiplier screen and exact support verification on CPU. No parameter-coordinate solve, new point, step choice, AD, GPU or training. Negative proof excludes only this empirical reserve13 model; positive or failed exact refinement remains undecided. No automatic retry or later GPU batch.'))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E517_READY_CPU_ONLY',positive_reserves=positive,OR_groups_passed=sum(g['passed'] for g in group_checks),exit_fact=fact)))


if __name__=='__main__':main()
