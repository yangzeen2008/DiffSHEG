"""Independent integer-dot reconstruction of the complete conditional witness."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from math import gcd
import hashlib,json,struct,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e519_exact_reserve_witness_v1 as p
from assets.finalize_e431_screen23_v1 import closed
from assets.audit_e273_single_real_field_precision_v1 import not_live


def common(values):
    denominator=1
    for v in values:denominator=denominator//gcd(denominator,v.denominator)*v.denominator
    return [v.numerator*(denominator//v.denominator) for v in values],denominator


def integer_dot(left,right):
    # One integer numerator and denominator, unlike worker Fraction term summation.
    n,d=left;m,e=right
    return F(sum(x*y for x,y in zip(n,m)),d*e)


def main():
    p.c.framework_free();began=time.monotonic()
    plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    for b in plan['input_bindings']:p.p.p.verify(b)
    for k in ('coefficient_binding','checks_binding'):p.p.p.verify(result[k])
    coefficient=p.read(result['coefficient_binding']['path']);checks=p.read(result['checks_binding']['path'])
    screen=p.read(plan['screen_plan_binding']['path']);dual=p.read(plan['positive_support_binding']['path'])
    sides=p.read(screen['side_reserve_binding']['path'])['rows'];ors=p.read(screen['OR_reserve_binding']['path'])
    original=p.read(plan['original_execution_plan_binding']['path'])
    base=p.read(original['E470_details_binding']['path']);actual=p.read('logs/e515_fixed_correction_20261020/actual_native_and_physical_all_original_gates_v1.json')
    model_path='logs/e430_complete_affine23_20261018/primitive_affine_contract23_v1.json'
    p.c.require(any(b['path']==model_path for b in plan['input_bindings'])
                and any(b['path']=='logs/e515_fixed_correction_20261020/actual_native_and_physical_all_original_gates_v1.json' for b in plan['input_bindings']),
                'Independent original definitions and actual residual observation are bound inputs')
    model=p.read(model_path);registry=p.read(screen['current_registry_binding']['path'])
    old=p.read(original['correction_coefficient_binding']['path'])
    a=[F(x) for x in coefficient['exact_coefficients']];floats=coefficient['serialized_coefficients'];rounded=[F(v) for v in floats]
    errors=[b-x for b,x in zip(rounded,a)];margin=F(coefficient['exact_uniform_conditional_margin'])
    blob=struct.pack('<13d',*json.loads(json.dumps(floats,allow_nan=False)))
    p.c.require(len(a)==len(rounded)==13 and coefficient['coefficient_bytes_hex']==blob.hex()
                and coefficient['coefficient_bytes_sha256']==hashlib.sha256(blob).hexdigest()
                and rounded==list(map(F,coefficient['exact_serialized_coefficients']))
                and errors==list(map(F,coefficient['exact_serialization_errors']))
                and coefficient['active_original_side_indices']==plan['fixed_support_indices']==dual['support_indices']
                and registry['point']['existing_direction_indices']==coefficient['current_existing_direction_indices']
                and not coefficient['coefficients_applied'],'Exactly the one saved scalar proposal and its binary64 bytes')
    vectors=[common(x) for x in (a,rounded,[abs(e) for e in errors],list(map(F,old['exact_serialized_coefficients'])))]
    primitives=[];old_errors=[];max_loss=F(0);minimum_exact=minimum_serial=None
    hx=hashlib.sha256();hr=hashlib.sha256();original_failed_exact=[];original_failed_serial=[]
    conditional_failed_exact=[];conditional_failed_serial=[];active=[];positive_reserves=0
    def budget():
        p.c.require(time.monotonic()-began<90,'Independent exact review90 seconds')
        p.c.require(not any(k.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for k in sys.modules),
                    'Independent audit uses standard library only; no solve, framework or model')
    for i,definition in enumerate(model['primitive_rows']):
        if i%128==0:budget()
        g=list(map(F,registry['primitive_plus_response_rows'][i]));encoded=common(g)
        b=F(base['all5985_actual_values'][i]['value']);v=F(actual['all5985_actual_values'][i]['value'])
        dx=integer_dot(encoded,vectors[0]);dr=integer_dot(encoded,vectors[1]);old_delta=integer_dot(encoded,vectors[3])
        rounding_loss=integer_dot(common([abs(x) for x in g]),vectors[2])
        primitives.append((b+dx,b+dr));old_errors.append(v-b-old_delta)
        for offset,orientation,name in ((0,-1,'upper_exact'),(1,1,'lower_exact')):
            side=2*i+offset;r=sides[side];bound=F(Decimal(definition[name]))
            base_slack=orientation*(b-bound);reserve=max(F(0),-orientation*old_errors[i])
            original_exact=orientation*(b+dx-bound);original_serial=orientation*(b+dr-bound)
            one=original_exact-reserve;two=original_serial-reserve
            scale=F(max(1.0,abs(float(base_slack)),max(abs(float(x)) for x in g)))
            p.c.require(r['original_side_index']==side and r['primitive_index']==i and r['key']==definition['key']
                        and F(r['exact_original_base_slack'])==base_slack and F(r['exact_empirical_reserve'])==reserve
                        and F(r['exact_reserved_base_slack'])==base_slack-reserve and F(r['exact_original_row_scale'])==scale,
                        'Independent actual primitive, original bound, observed residual and original scaling')
            positive_reserves+=reserve>0;max_loss=max(max_loss,rounding_loss/scale)
            minimum_exact=one/scale if minimum_exact is None else min(minimum_exact,one/scale)
            minimum_serial=two/scale if minimum_serial is None else min(minimum_serial,two/scale)
            if original_exact<0:original_failed_exact.append(side)
            if original_serial<0:original_failed_serial.append(side)
            if one<0:conditional_failed_exact.append(side)
            if two<0:conditional_failed_serial.append(side)
            hx.update(('{}|{}\n'.format(side,one)).encode('ascii'));hr.update(('{}|{}\n'.format(side,two)).encode('ascii'))
            if side in plan['fixed_support_indices']:
                j=plan['fixed_support_indices'].index(side)
                row=[orientation*x for x in g]+[-scale];rhs=-(base_slack-reserve)
                p.c.require(row==list(map(F,coefficient['exact_active_matrix'][j]))
                            and rhs==F(coefficient['exact_active_rhs'][j]) and one==scale*margin,
                            'All frozen active equalities reconstructed without solving')
                active.append(side)
    p.c.require(len(model['primitive_rows'])==5985 and len(sides)==11970 and positive_reserves==5985
                and active==plan['fixed_support_indices'] and not any((original_failed_exact,original_failed_serial,
                    conditional_failed_exact,conditional_failed_serial))
                and hx.hexdigest()==checks['exact_conditional_check_sha256']
                and hr.hexdigest()==checks['serialized_conditional_check_sha256']
                and minimum_exact==F(checks['minimum_exact_conditional_scaled_slack'])==margin>0
                and minimum_serial==F(checks['minimum_serialized_conditional_scaled_slack_exact'])
                and max_loss==F(checks['exact_maximum_scaled_scalar_rounding_loss'])
                and margin-max_loss==F(checks['exact_guaranteed_serialized_conditional_margin'])>0
                and minimum_serial>=margin-max_loss,'Independent exact and serialized full conjunction and scalar-rounding bound')
    cursor=0;groups=[]
    for j,group in enumerate(model['existential_obligations']):
        p.c.require(group['operator'] in ('some_cell_le','some_cell_ge'),'Known original existential operator')
        sign=-1 if group['operator']=='some_cell_le' else 1;bound=F(Decimal(group['bound_exact']))
        counts=[0]*4;witness=None
        for i in group['candidate_primitive_indices']:
            if cursor%256==0:budget()
            r=ors['alternatives'][cursor];cursor+=1
            b=F(base['all5985_actual_values'][i]['value']);reserve=max(F(0),-sign*old_errors[i])
            original_base=sign*(b-bound);one=sign*(primitives[i][0]-bound);two=sign*(primitives[i][1]-bound)
            p.c.require(r['group_index']==j and r['primitive_index']==i and F(r['exact_empirical_reserve'])==reserve
                        and F(r['exact_original_base_slack'])==original_base
                        and F(r['exact_reserved_base_slack'])==original_base-reserve,'Each original OR alternative and its own reserve')
            good=[one>=0,one-reserve>=0,two>=0,two-reserve>=0]
            counts=[n+yes for n,yes in zip(counts,good)]
            if witness is None and all(good):witness=dict(primitive_index=i,exact_reserved_slack=str(one-reserve),serialized_reserved_slack=str(two-reserve))
        row=dict(metric=group['metric'],candidate_count=len(group['candidate_primitive_indices']),original_exact_satisfied=counts[0],
            conditional_exact_satisfied=counts[1],original_serialized_satisfied=counts[2],conditional_serialized_satisfied=counts[3])
        p.c.require(row==checks['OR_groups'][j] and min(counts)>0 and witness is not None,'All original and strengthened OR alternatives independently recounted')
        groups.append(dict(row,shared_exact_and_serialized_witness=witness))
    # Independent primal/dual equality certifies the conjunction max-min optimum,
    # unlike E518's positive dual-feasible value alone.
    weights=list(map(F,dual['exact_unscaled_normalized_proof_weights']));ids=plan['fixed_support_indices']
    weighted_g=[sum(w*(1 if side%2 else -1)*F(registry['primitive_plus_response_rows'][side//2][j])
                    for w,side in zip(weights,ids)) for j in range(13)]
    weighted_base=sum(w*F(sides[i]['exact_reserved_base_slack']) for w,i in zip(weights,ids))
    weighted_scale=sum(w*F(sides[i]['exact_original_row_scale']) for w,i in zip(weights,ids))
    p.c.require(all(w>0 for w in weights) and sum(weights)==1 and weighted_g==[0]*13
                and weighted_base/weighted_scale==margin==F(dual['exact_positive_dual_feasible_objective'])
                and len(groups)==7 and cursor==13680,'Exact feasible primal attains the independently reconstructed dual upper bound')
    out=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    p.c.require(not out['errors'] and out['resources_closed'] and closed(out['owned_cleanup']),'Original exact worker native resources closed')
    proc=out['owned_cleanup']['popen_close']['original_process']
    fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    for b in plan['input_bindings']:p.p.p.verify(b)
    budget();p.save('independent_integer_dot_full_conditional_witness_v1.json',dict(
        status='PASS_INDEPENDENT_EXACT_AND_BINARY64_FULL_CONDITIONAL_AFFINE_WITNESS',
        algorithm='Integer common-denominator dot products, direct original primitive/bound/residual reconstruction; no new solve',
        coefficient_binding=result['coefficient_binding'],checks_binding=result['checks_binding'],original_sides=11970,
        positive_side_reserves=positive_reserves,original_exact_failed_sides=original_failed_exact,
        original_serialized_failed_sides=original_failed_serial,conditional_exact_failed_sides=conditional_failed_exact,
        conditional_serialized_failed_sides=conditional_failed_serial,exact_conditional_check_sha256=hx.hexdigest(),
        serialized_conditional_check_sha256=hr.hexdigest(),OR_alternatives=cursor,OR_groups=groups,
        exact_conjunctive_maximum_uniform_scaled_margin=str(margin),exact_scalar_rounding_loss_bound=str(max_loss),
        exact_guaranteed_serialized_conditional_margin=str(margin-max_loss),
        exact_minimum_serialized_conditional_margin=str(minimum_serial),primal_dual_gap_exact='0',
        conditional_affine_feasibility_certified=True,conjunctive_maxmin_optimality_exactly_certified=True,
        conditional_OR_feasibility_certified=True,original_scientific_bounds_unchanged=True,
        empirical_reserve_error_bound_certified=False,actual_network_feasibility_claim=False,coefficients_applied=False,
        actual_quality='169/173_UNCHANGED_NOT_FULLY_ACCEPTED',original_CPU_exit_fact=fact,
        original_sources_model_trainer_manuscript_and_inputs_preserved=True,
        new_exact_systems_solved_this_audit=0,new_numerical_solver_calls=0,new_GPU_calls=0,new_parameter_points=0,
        new_output_points=0,optimizer_updates=0,CPU_review_seconds=time.monotonic()-began))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E519_CONDITIONAL_WITNESS',margin=float(margin),
        serialized_guaranteed_margin=float(margin-max_loss),primal_dual_gap='0',OR_groups=7,original_CPU_exit_fact=fact)))


if __name__=='__main__':main()
