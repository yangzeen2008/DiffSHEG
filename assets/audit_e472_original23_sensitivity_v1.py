"""CPU coverage/conditioning audit of saved anchor responses, without a solve.

No coefficient, direction, output or parameter candidate is constructed. Matrix
decompositions describe the original coordinates, not parameter-space distances.
"""
from pathlib import Path
import hashlib
import json
import math
import os
import sys
import time
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
NS='logs/e472_original23_sensitivity_20261020'
OUT=ROOT/NS
SCOPE='logs/e471_saved_real_transfer_diagnosis_20261020/next_CPU_original23_sensitivity_design_scope_v1.json'
SHA='ac54d9e49bf759725fa11d2d54235377f8c231ed2b94ca7ff00da4065ac32b85'
START=time.monotonic()
INPUTS={}


def require(ok,msg):
    if not ok:raise RuntimeError(msg)
    if time.monotonic()-START>120:raise RuntimeError('CPU audit 120 second deadline')


def snap(path):
    b=(ROOT/path).read_bytes()
    return dict(path=path,bytes=len(b),sha256=hashlib.sha256(b).hexdigest())


def frozen(b):
    require(snap(b['path'])==b,'Frozen input: '+b['path'])
    INPUTS[b['path']]=b
    return json.loads((ROOT/b['path']).read_bytes())


def save(name,x):
    b=(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    require(len(b)<16<<20,'Bounded report bytes')
    with (OUT/name).open('xb') as f:require(f.write(b)==len(b),'Exclusive publication')
    return snap(NS+'/'+name)


def spectrum(x):
    norms=np.linalg.norm(x,axis=1)
    require(bool(np.all(norms>0)),'No zero projected row for conditioning')
    s=np.linalg.svd(x/norms[:,None],compute_uv=False)
    tol=float(max(x.shape)*np.finfo(np.float64).eps*s[0])
    return dict(row_normalized=True,column_coordinates='original23 stored unit-direction coordinates; no full23 Gram whitening',
                shape=list(x.shape),singular_values=s.tolist(),numerical_rank=int(np.count_nonzero(s>tol)),
                diagnostic_rank_tolerance=tol,condition_number=float(s[0]/s[-1]),
                not_a_feasibility_certificate=True)


def row_audit(index,key,g,anchor_value,actual_value,actual_slack):
    norm=float(np.linalg.norm(g)); j=int(np.argmax(np.abs(g)))
    return dict(index=index,key=key,anchor_value=anchor_value,actual_value=actual_value,
                actual_original_slack=actual_slack,anchor_plus23=g.tolist(),
                anchor_projected_norm=norm,stored_exact_zero_count=int(np.count_nonzero(g==0)),
                stored_positive_count=int(np.count_nonzero(g>0)),stored_negative_count=int(np.count_nonzero(g<0)),
                max_absolute_column=j,max_absolute_sensitivity=float(abs(g[j])),
                current_parameter_derivative_measured=False,
                stored_signs_not_interval_certified=True)


def main():
    require(not OUT.exists(),'Fresh E472 diagnosis namespace')
    b=snap(SCOPE);require(b['sha256']==SHA,'Accepted CPU design scope');scope=frozen(b)
    data={}
    for b in scope['input_bindings']:data[Path(b['path']).name]=frozen(b)
    model=frozen(scope['original_response_model_binding'])
    arrb=scope['original_response_arrays_binding'];require(snap(arrb['path'])==arrb,'Original complete23 arrays');INPUTS[arrb['path']]=arrb
    with np.load(ROOT/arrb['path'],allow_pickle=False) as z:
        N=z['native_plus'].copy();M=z['native_minus'].copy();A=z['primitive_response'].copy();C=z['conjunctive_matrix'].copy();base=z['primitive_base'].copy()
    require(N.shape==M.shape==(173,23) and A.shape==(5985,23) and C.shape==(11970,23),'All original matrix shapes')
    require(np.array_equal(N,-M) and np.array_equal(C[::2],A) and np.array_equal(C[1::2],-A),'Original signed response relations')
    require(all(np.isfinite(x).all() for x in (N,M,A,C,base)),'Finite original matrices')
    metrics=data['all173_anchor_proxy_actual_margin_changes_v1.json']['rows']
    primitive=data['all5985_saved_stage_decomposition_v1.json']['rows']
    sides=data['all5985_saved_stage_decomposition_v1.json']['all_failed_sides']
    metric_by={r['metric']:r for r in metrics}; primitive_by={r['key']:r for r in model['primitive_rows']}
    guards=model['native173_original_direct_guards'];rows=[];branches=[]
    require(len(guards)==len(metrics)==173 and len(primitive)==5985 and len(model['direction_order'])==23,'All original identities')
    for old,r in zip(model['primitive_rows'],primitive):
        require(old['index']==r['index'] and old['key']==r['key'] and old['base']==r['anchor']==base[r['index']],'Primitive identity and original bases')
    for i,g in enumerate(guards):
        q=metric_by[g['metric']]
        require(g['E346_value']==q['anchor'] and g['original_native_cap']==q['original_cap'],'Native identity/anchor/cap')
        row=row_audit(i,g['metric'],N[i],q['anchor'],q['actual'],q['actual_slack'])
        row.update(kind=g['kind'],originally_passing=q['anchor_slack']>=0,currently_passing=q['actual_slack']>=0,
                   transition=q['transition'],derivative_anchor='E346',
                   historical_current_parameter_derivative_available_field=g['current_parameter_derivative_available'])
        rows.append(row)
        if g['kind']=='native_absolute_amplitude_error':
            terms=g['exact_same_span_energy_terms'];stages={}
            for stage in ('anchor','proxy','actual'):
                e=math.fsum(primitive[primitive_by[t['energy_key']]['index']][stage]*t['weight_numerator']/t['weight_denominator'] for t in terms)
                require(e>0,'Saved positive amplitude energy')
                signed=math.sqrt(e)-g['target_amplitude']
                stages[stage]=dict(energy=e,signed_amplitude_minus_target=signed,abs_branch_sign=1 if signed>0 else -1 if signed<0 else 0)
                require(math.isclose(abs(signed),q[stage],rel_tol=2e-12,abs_tol=2e-13),'Saved amplitude/native formula readback only')
            branches.append(dict(metric=g['metric'],kind=g['kind'],stages=stages,
                                 branch_changed=stages['anchor']['abs_branch_sign']!=stages['actual']['abs_branch_sign'],
                                 target_or_primitive_changed=False))
        elif g['kind'] in ('native_absolute_face_extreme_error','native_maximum_adjacent_angle'):
            if g['kind']=='native_absolute_face_extreme_error':
                pool=[r for r in model['primitive_rows'] if r['family']=='raw_face' and r['lineage']['channel_index'] in g['group_indices']]
                sign=-1 if g['extreme']=='min' else 1
                fn=lambda v:abs(v-g['target_extreme'])
            else:
                pool=[r for r in model['primitive_rows'] if r['family']=='transition_energy' and r['lineage']['joint_index'] in g['group_indices'] and r['lineage']['frame_to'] in g['committed_endpoints']]
                sign=1;fn=math.sqrt
            stages={}
            for stage in ('anchor','proxy','actual'):
                chosen=max(sign*primitive[r['index']][stage] for r in pool)
                active=[r for r in pool if sign*primitive[r['index']][stage]==chosen]
                value=sign*chosen
                require(math.isclose(fn(value),q[stage],rel_tol=2e-12,abs_tol=2e-13),'Saved extreme/native formula readback only')
                stages[stage]=dict(raw_extreme=value,active_indices=[r['index'] for r in active],active_keys=[r['key'] for r in active])
            branches.append(dict(metric=g['metric'],kind=g['kind'],stages=stages,
                                 branch_changed=stages['anchor']['active_indices']!=stages['actual']['active_indices'],
                                 existential_witness_selected=False))
    # All branches are descriptive of saved arrays, never frozen as future OR witnesses.
    failed=[]
    for s in sides:
        i=s['primitive_index'];j=s['original_side_index'];r=primitive[i]
        row=row_audit(j,r['key'],C[j],r['anchor'],r['actual'],s['actual_slack'])
        row.update(primitive_index=i,side=s['side'],proxy_slack=s['proxy_slack'],
                   real_margin_consumption=s['consumed_margin'],
                   consumption_to_anchor_projected_norm=s['consumed_margin']/float(np.linalg.norm(C[j])),
                   ratio_is_original_coefficient_dual_scale_not_a_step=True)
        failed.append(row)
    F=C[[r['index'] for r in failed]]
    native_spectrum=spectrum(N);physical_spectrum=spectrum(F)
    # Pairwise coupling of failed rows is dimensionless after row normalization.
    q=F/np.linalg.norm(F,axis=1)[:,None];pairs=[]
    for i in range(len(failed)):
        for j in range(i):
            cosine=float(np.dot(q[i],q[j]))
            pairs.append(dict(left=failed[i]['key'],right=failed[j]['key'],cosine=cosine,absolute_cosine=abs(cosine)))
    pairs.sort(key=lambda r:r['absolute_cosine'],reverse=True)
    passing=[i for i,r in enumerate(rows) if r['currently_passing']]
    original=[i for i,r in enumerate(rows) if r['originally_passing']]
    axes=[]
    for j in range(23):
        for sign in (1,-1):
            v=sign*F[:,j];nv=sign*N[:,j]
            axes.append(dict(existing_direction_index=j,existing_direction=model['direction_order'][j],sign_view=sign,
                             failed_sides_improving=int(np.count_nonzero(v<0)),failed_sides_worsening=int(np.count_nonzero(v>0)),
                             failed_sides_stored_zero=int(np.count_nonzero(v==0)),
                             current163_native_positive_sensitivity_count=int(np.count_nonzero(nv[passing]>0)),
                             original147_native_positive_sensitivity_count=int(np.count_nonzero(nv[original]>0)),
                             no_step_or_direction_constructed=True,anchor_only_not_current_response=True,
                             signs_from_saved_floats_not_certified_intervals=True))
    require(len(failed)==11 and len(passing)==163 and len(original)==147,'Full failure and passing sets retained')
    require(all(r['anchor_projected_norm']>0 for r in failed+rows),'All targeted and protected native rows covered in original projection')
    require('torch' not in sys.modules and not any(x.split('.')[0] in ('models','datasets','trainers','scipy') for x in sys.modules),'No model/AD/solver imports')
    # Preserve original model/trainer/manuscript bindings, not just matrices.
    old=frozen(next(b for b in data['CPU_diagnosis_result_v1.json']['input_bindings'] if b['path'].endswith('/execution_plan_v1.json')))
    for x in old['protected']:
        b=x['binding']
        require(snap(b['path'])==b,'Protected source/manuscript bytes unchanged')
        INPUTS[b['path']]=b
    OUT.mkdir()
    artifacts=[save('all173_original23_projected_sensitivity_v1.json',dict(rows=rows,direction_order=model['direction_order'],no_current_derivatives=True)),
               save('all77_nonlinear_native_branch_readback_v1.json',dict(rows=branches,counts_by_kind={k:sum(r['kind']==k for r in branches) for k in set(r['kind'] for r in branches)},
                     changed_counts_by_kind={k:sum(r['kind']==k and r['branch_changed'] for r in branches) for k in set(r['kind'] for r in branches)},
                     descriptive_active_sets_only=True,no_future_existential_witness_frozen=True)),
               save('failed11_coverage_conditioning_and_coupling_v1.json',dict(failed_sides=failed,
                     all173_native_spectrum=native_spectrum,failed11_physical_spectrum=physical_spectrum,
                     all55_failed_side_pairs=pairs,all46_existing_signed_axis_views=axes,
                     parameter_Gram23_available=False,no_rank_or_axis_count_is_feasibility_proof=True))]
    for b in INPUTS.values():require(snap(b['path'])==b,'All bound inputs unchanged')
    result=dict(status='COMPLETE_E472_CPU_ORIGINAL23_COVERAGE_AND_LOCAL_DESIGN_AUDIT',
                source_binding=snap('assets/audit_e472_original23_sensitivity_v1.py'),input_bindings=list(INPUTS.values()),artifact_bindings=artifacts,
                all173_native_nonzero=True,failed11_original_projected_nonzero=True,
                numerical_native_rank=native_spectrum['numerical_rank'],numerical_failed11_rank=physical_spectrum['numerical_rank'],
                failed11_row_normalized_condition=physical_spectrum['condition_number'],
                maximum_failed_sides_improving_in_one_saved_signed_axis=max(r['failed_sides_improving'] for r in axes),
                nonlinear_branch_changes=sum(r['branch_changed'] for r in branches),
                current_E470_parameter_derivatives_measured=False,current_point_feasibility='NOT_EVALUATED',
                same_real_quality='163/173_SAME_SAVED_POINT_REJECTED',new_GPU_calls=0,new_model_calls=0,new_AD_calls=0,
                new_parameter_points=0,new_output_points=0,new_direction_points=0,new_solver_calls=0,optimizer_updates=0,
                training_authorized=False,sealed_holdout_read=False,no_subprocesses=True,seconds=time.monotonic()-START)
    save('CPU_audit_result_v1.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('input_bindings','artifact_bindings')},ensure_ascii=False))


if __name__=='__main__':main()
