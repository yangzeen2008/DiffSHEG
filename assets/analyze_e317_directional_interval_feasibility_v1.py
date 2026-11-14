# -*- coding: utf-8 -*-
"""CPU feasibility of 42 frozen scalar affine intervals on one existing direction.

This consumes saved numerical derivatives; it does not evaluate a model or choose
a parameter step. Exact rational checks certify only the supplied scalar model.
"""
from pathlib import Path
from fractions import Fraction
import json, math, sys, time

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c

NS = 'logs/e317_directional_interval_feasibility_20261016'
OUT = ROOT / NS
SOURCE = 'assets/analyze_e317_directional_interval_feasibility_v1.py'

def read(path):
    return json.loads((ROOT / path).read_bytes())

def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
    return c.snapshot(NS + '/' + name)['binding']

def exact(value):
    return Fraction.from_float(value)

def analyze(rows, derivatives, tag):
    intervals = []
    for row in rows:
        key = row['key']; d = derivatives[key][tag]
        c.require(math.isfinite(d) and d != 0, 'Every supplied directional slope nonzero and finite')
        l, u = row['lower_rhs'], row['upper_rhs']
        c.require(math.isfinite(l) and math.isfinite(u) and l <= u, 'Finite ordered original RHS')
        a, b = exact(l) / exact(d), exact(u) / exact(d)
        lo, hi = min(a, b), max(a, b)
        lo_side, hi_side = ('lower', 'upper') if d > 0 else ('upper', 'lower')
        c.require(math.isclose(float(lo), min(l/d, u/d), rel_tol=1e-14, abs_tol=1e-14)
                  and math.isclose(float(hi), max(l/d, u/d), rel_tol=1e-14, abs_tol=1e-14), 'Float and exact-rational interval paths')
        intervals.append(dict(key=key, slope=d, lower_t=float(lo), upper_t=float(hi),
                              lower_rhs=l, upper_rhs=u, lower_side=lo_side, upper_side=hi_side,
                              anchor_legal=row['currently_admissible'], exact_lower=lo, exact_upper=hi))
    def summarize(subset):
        lower = max(subset, key=lambda x: x['exact_lower'])
        upper = min(subset, key=lambda x: x['exact_upper'])
        # Normalize two real inequalities to -t <= -L and t <= U.
        # Positive multipliers 1/|D| give 0 <= U-L, an exact contradiction.
        cancellation = -exact(lower['slope'])/abs(exact(lower['slope'])) if lower['lower_side']=='lower' else exact(lower['slope'])/abs(exact(lower['slope']))
        cancellation += -exact(upper['slope'])/abs(exact(upper['slope'])) if upper['upper_side']=='lower' else exact(upper['slope'])/abs(exact(upper['slope']))
        rhs_sum = upper['exact_upper'] - lower['exact_lower']
        c.require(cancellation == 0 and rhs_sum < 0, 'Two positively weighted inequalities contradict exactly for supplied binary scalars')
        return dict(regions=len(subset), signed_affine_feasible=False, nonnegative_affine_feasible=False,
                    necessary_lower_t=float(lower['exact_lower']), necessary_upper_t=float(upper['exact_upper']),
                    lower_region=lower['key'], upper_region=upper['key'],
                    lower_constraint_side=lower['lower_side'], upper_constraint_side=upper['upper_side'],
                    lower_positive_multiplier=1/abs(lower['slope']), upper_positive_multiplier=1/abs(upper['slope']),
                    exact_weighted_lhs_zero=True, exact_weighted_rhs_negative=True,
                    weighted_rhs_float=float(rhs_sum),
                    weighted_rhs_fraction=dict(numerator=str(rhs_sum.numerator), denominator=str(rhs_sum.denominator)))
    groups = list(dict.fromkeys(row['key'].split('/')[0] for row in rows))
    per_group = {g:summarize([x for x in intervals if x['key'].startswith(g+'/')]) for g in groups}
    positive = [x for x in intervals if x['exact_lower']>0]
    negative = [x for x in intervals if x['exact_upper']<0]
    neutral = [x for x in intervals if x['exact_lower']<=0<=x['exact_upper']]
    c.require(len(positive)==5 and len(negative)==18 and len(neutral)==19, 'All original failing and legal regions retained')
    pair = [positive[0], negative[0]]  # Frozen original source order, not smallest numerical slope.
    return dict(scale=tag, all42=summarize(intervals), each_group=per_group,
                canonical_opposite_sign_pair=summarize(pair),
                strictly_positive_regions=[x['key'] for x in positive],
                strictly_negative_regions=[x['key'] for x in negative],
                zero_allowed_regions=[x['key'] for x in neutral],
                intervals=[{k:v for k,v in row.items() if not k.startswith('exact_')} for row in intervals])

def main():
    c.framework_free(); start=time.monotonic()
    c.require(not OUT.exists(), 'Fresh CPU-only scalar audit namespace')
    paths = dict(numeric='logs/e313_region_information_20261015/all42_saved_output_directional_derivatives_v1.json',
                 interval_review='logs/e310_individual_intervals_20261015_r2/review_v1.json',
                 original_bounds='logs/e303_activity_restoration_20261014/native_interval_bank_v1.json',
                 reuse_review='logs/e313_region_information_20261015/author_review_v1.json',
                 reuse_plan='logs/e313_region_information_20261015/CPU_plan_v1.json',
                 point_review='logs/e312_parameter_direction_20261015/author_review_v1.json',
                 no_GPU_decision='logs/e314_first_basis_batch_20261015/execution_decision_v1.json')
    numeric=read(paths['numeric']); old=read(paths['interval_review']); reuse=read(paths['reuse_review'])
    previous=read(paths['reuse_plan']); point=read(paths['point_review'])
    c.require(c.snapshot(paths['numeric'])['binding']==reuse['all42_numerical_binding'] and reuse['passed_existing_checks']==21,
              'Actual previously reviewed 210 energies and all42 directional derivatives')
    paths['point_raw']=point['raw_binding']['path']
    for name in ('interval_review','original_bounds','point_raw'):
        expected=next(b for b in previous['bindings'] if b['path']==paths[name])
        c.require(c.snapshot(paths[name])['binding']==expected, 'Original reviewed physical inputs and raw points retained')
    inputs={role:c.snapshot(path) for role,path in paths.items()}
    sources=[c.snapshot(SOURCE),c.snapshot('assets/probe_e250_cold_sampling_cost_v2.py')]
    protected=[c.snapshot(x) for x in ('models/transformer.py','models/flow_matching.py','trainers/ddpm_beat_trainer.py',
                                     'article/thesis_draft.md','article/thesis_draft_2026-10-16_parameter_information_gap.md')]
    OUT.mkdir()
    save('CPU_plan_v1.json',dict(status='FROZEN_EXISTING_DIRECTION_AFFINE_FEASIBILITY_ONLY', inputs=inputs, sources=sources,
         protected=protected, CPU_seconds=60, fixed_h=[1e-4,5e-5],
         direction_binding=numeric['direction_binding'], anchor_hash=numeric['anchor_hash'],
         rule='Sign-aware all42 interval intersection at both old resolutions; exact rational inequality certificate; six anatomical subsets; source-order opposing-sign witness',
         all19_currently_legal_rows_retained=True, no_candidate_or_t_selected=True,
         numerical_derivative_error_bound_available=False, new_GPU_calls=0,new_parameter_points=0,new_parameter_VJPs=0,new_parameter_solutions=0,new_updates=0))
    rows=old['interval_rows']; bounds=read(paths['original_bounds'])['intervals']
    keys=[x['key'] for x in rows]
    c.require(len(keys)==len(set(keys))==42 and set(keys)==set(numeric['central_derivatives'])==set(bounds), 'Exactly frozen 42 regions, no row dropped')
    max_anchor=0.; max_rhs=0.; max_recomputed_derivative=0.; actual_points=[]
    for row in rows:
        k=row['key']; b=bounds[k]; anchor=numeric['energies']['anchor'][k]
        max_anchor=max(max_anchor,abs(anchor-row['energy']))
        max_rhs=max(max_rhs,abs(b['lower_energy']-row['energy']-row['lower_rhs']),abs(b['upper_energy']-row['energy']-row['upper_rhs']))
        c.require(row['currently_admissible']==(row['lower_rhs']<=0<=row['upper_rhs']), 'Original legality and RHS agree')
        for tag,h in [('h',1e-4),('half_h',5e-5)]:
            value=(numeric['energies']['joint_Adam_'+tag+'_plus'][k]-numeric['energies']['joint_Adam_'+tag+'_minus'][k])/(2*h)
            max_recomputed_derivative=max(max_recomputed_derivative,abs(value-numeric['central_derivatives'][k][tag]))
    c.require(max_anchor<1e-12 and max_rhs<1e-14 and max_recomputed_derivative==0, 'Original RHS, anchor, and all84 numerical derivatives reproduced')
    for name,energies in numeric['energies'].items():
        failures=[k for k in keys if not bounds[k]['lower_energy']<=energies[k]<=bounds[k]['upper_energy']]
        actual_points.append(dict(point=name,energy_interval_violations=len(failures),violating_regions=failures,
                                 already_existing_output=True,new_candidate=False))
    audits={tag:analyze(rows,numeric['central_derivatives'],tag) for tag in ('h','half_h')}
    a,b=audits.values()
    stable=all(a[key]==b[key] for key in ('strictly_positive_regions','strictly_negative_regions','zero_allowed_regions'))
    c.require(stable, 'Sign requirements identical at both already fixed resolutions')
    for g in a['each_group']:
        c.require(a['each_group'][g]['lower_region']==b['each_group'][g]['lower_region'] and a['each_group'][g]['upper_region']==b['each_group'][g]['upper_region'], 'Same anatomical contradiction witnesses at both resolutions')
    decision=read(paths['no_GPU_decision'])
    c.require(not decision['GPU_execution_authorized'] and not decision['execution_launched'], 'Explicit user CPU-only decision retained')
    for name in ('run_consumed_v1.json','user_authorization_v1.json'):
        c.require(not (ROOT/'logs/e314_first_basis_batch_20261015'/name).exists(), 'No subsequent GPU launch or authorization')
    for item in list(inputs.values())+sources+protected:c.verify(item)
    elapsed=time.monotonic()-start;c.require(elapsed<60, 'CPU scalar analysis under60 seconds')
    report=dict(status='PASS_ALL42_FIXED_DIRECTION_AFFINE_INFEASIBILITY_ONLY',scales=audits,
                CPU_plan_binding=c.snapshot(NS+'/CPU_plan_v1.json')['binding'],source_binding=c.snapshot(SOURCE)['binding'],
                derivative_values_recomputed=84,maximum_derivative_recompute_error=max_recomputed_derivative,
                maximum_anchor_energy_error=max_anchor,maximum_original_RHS_error=max_rhs,
                all42_rows_retained=True,originally_legal_rows_retained=19,opposite_sign_requirements_stable=True,
                actual_existing_point_checks=actual_points,
                canonical_witness_rule='First strictly positive and first strictly negative interval in original E310 source order',
                exact_certificate_scope='Exact rational inequalities for supplied Float64 central-difference slopes and RHS only',
                parameter_direction=numeric['direction_binding'],parameter_anchor=numeric['anchor_hash'],
                NOT_original_E305_correction_direction=True,finite_difference_steps=numeric['fixed_h'],
                numerical_derivative_error_bound_available=False,all42_parameter_pairings_available=False,
                full_parameter_space_infeasibility_proved=False,nonlinear_ray_infeasibility_proved=False,
                no_candidate_or_t_selected=True,new_GPU_calls=0,new_parameter_points=0,new_parameter_VJPs=0,
                new_parameter_solutions=0,new_updates=0,old_quality_STOP=True,quality='NOT_EVALUATED',training_admitted=False,
                CPU_seconds=elapsed)
    binding=save('author_review_v1.json',report)
    print(json.dumps(dict(status=report['status'],binding=binding,CPU_seconds=elapsed,
                         positive=5,negative=18,neutral=19,group_infeasibilities=6,existing_point_violations=[x['energy_interval_violations'] for x in actual_points])))

if __name__=='__main__':main()
