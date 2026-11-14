"""One new cost normal, saved finite witness, exact eleven-row Schur proof."""
from fractions import Fraction as F
import math
from pathlib import Path
import numpy as np
from utils.c010_es_owned_process import require,bounded_json,file_binding,Identity
from utils.c010_range_finite_readback_v1 import read


def solve_exact(A,b):
    a=[list(row)+[v] for row,v in zip(A,b)];n=len(a)
    for k in range(n):
        require(a[k][k]>0,'Existing positive definite block pivot')
        for i in range(k+1,n):
            q=a[i][k]/a[k][k]
            for j in range(k,n+1):a[i][j]-=q*a[k][j]
    x=[F(0)]*n
    for k in range(n-1,-1,-1):x[k]=(a[k][-1]-sum((a[k][j]*x[j] for j in range(k+1,n)),F(0)))/a[k][k]
    return x


def run(p,root):
    from utils.c010_right_block_amplitude_v1 import numpy_cost
    from utils.c010_arm_zero_update_pipeline import _verify_arrays
    root=Path(root);w=read(root/'worker_result_v1.json');token=read(root/'owner_token_v1.json');exit=read(root/'worker_owner_receipt_v1.json')
    require(w['failure'] is None and w['protocol_sha256']==token['protocol_sha256'] and w['attempt_nonce']==token['nonce']
        and w['fields']==2400 and w['model_parameter_VJPs']==1 and w['all_states_unchanged'] and w['committed_updates']==w['parameter_perturbations']==0
        and exit['return_code']==0 and not exit['kernel_job_remaining'] and not Identity(**exit['child']).alive(),'Native worker complete and exited before CPU cache read')
    generation=read(w['generation_binding']['path']);require(generation['identity']==p['identity'] and generation['same_point_forward_exact']
        and generation['source_parameter_hash']==p['expected_original_parameter_hash'],'Exact Solomon full-history graph at W544')
    b=generation['arrays_binding'];require(file_binding(b['path'])==b,'New graph capture immutable')
    with np.load(b['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    require(_verify_arrays(arrays,np)==generation['protection'],'All saved own-history and protected coordinates')
    b=p['baseline_generation_binding'];require(file_binding(b['path'])==b,'Original baseline intact')
    with np.load(b['path'],allow_pickle=False) as z:
        require(set(z.files)==set(arrays) and all(np.array_equal(z[k],v) for k,v in arrays.items()),'All34 graph-mode arrays reproduce original baseline')
    b=p['target_archive_binding'];require(file_binding(b['path'])==b,'One existing exposed target cache')
    with np.load(b['path'],allow_pickle=False) as z:native=numpy_cost(arrays['candidate_committed'],z['target'],z['mean'],z['std'])
    before=read(root/'cost_before_VJP_v1.json')
    old=read(p['finite_original_readback_binding']['path']);source=old['source_results'][2]
    row=next(x for x in source['native_rows'] if x['start']==40 and x['stop']==50 and x['group']=='right_arm')
    require(source['identity']==p['identity'] and abs(native['error']-row['absolute_GT_errors_radians']['baseline'])<1e-12
        and abs(before['scalar']-native['error'])<2e-6,'FP32 cost and unchanged original CPU native amplitude')
    b=w['gradient_binding'];require(file_binding(b['path'])==b,'Bound new complete derivative')
    def vector(b,keys):
        require(file_binding(b['path'])==b,'Saved derivative bytes unchanged')
        with np.load(b['path'],allow_pickle=False) as z:blocks=[z[k].copy() for k in keys]
        require([x.shape for x in blocks]==[(24,65),(24,64)] and all(np.isfinite(x).all() for x in blocks),'Named full3096 coordinates')
        return np.concatenate([x.astype(np.float64).ravel() for x in blocks])
    new=vector(b,('DC','AC'));inventory=read(p['ten_registry_binding']['path'])
    gradients=[vector(x['binding'],x['keys']) for x in inventory['rows']]
    require(len(gradients)==10 and inventory['saved_Gram_positive_definite'],'Reuse known10 exact PD proof, no old Gram recomputation')
    b=p['finite_witness_packet_binding'];require(file_binding(b['path'])==b,'Original fixed common finite step')
    with np.load(b['path'],allow_pickle=False) as z:
        delta=np.concatenate([(z['plus_'+k].astype(np.float64)-z['baseline_'+k].astype(np.float64)).ravel() for k in ('DC','AC')])
    prediction=math.fsum(float(a)*float(d) for a,d in zip(new,delta));observed=row['plus_error_change']
    gate=p['numeric_gate'];tau=gate['tau_absolute']+gate['tau_relative']*abs(native['error'])
    witness=dict(kind='EXISTING_ONE_SIDED_FINITE_WITNESS_NOT_CENTRAL_DIFFERENCE',predicted=prediction,observed=observed,
        absolute_error=abs(prediction-observed),limit=2*tau+gate['central_remainder_relative']*abs(prediction),
        resolved=abs(prediction)>gate['span_resolution_factor']*2*tau)
    witness['consistent']=witness['resolved'] and witness['absolute_error']<=witness['limit']
    geometry=None
    if witness['consistent']:
        A=[[F(x) for x in row] for row in inventory['Gram_exact']]
        v=[F.from_float(float(x)) for x in new]
        cross=[sum((a*F.from_float(float(b)) for a,b in zip(v,g)),F(0)) for g in gradients]
        squared=sum((a*a for a in v),F(0));x=solve_exact(A,cross)
        schur=squared-sum((a*b for a,b in zip(cross,x)),F(0))
        require(squared>0 and schur>=0,'Exact saved derivative Gram nonnegative Schur')
        geometry=dict(status='ELEVEN_INDEPENDENT_SAVED_ROWS_STRICT_COMMON_DESCENT_EXISTS' if schur>0 else 'DEPENDENT_NEW_ROW_FEASIBILITY_UNKNOWN',
            old_Gram_entries_reused=100,new_unique_exact_products=11,cross_exact=[str(q) for q in cross],new_squared_norm_exact=str(squared),
            old_block_solution_exact=[str(q) for q in x],Schur_exact=str(schur),Schur_fraction_of_new_norm=float(schur/squared),
            common_strict_descent_in_saved_model=schur>0,complete76_feasibility='UNKNOWN',common_descent_infeasible=False)
        if schur>0:
            g=np.stack(gradients+[new]);norms=np.linalg.norm(g,axis=1);n=g/norms[:,None]
            exact=[r+[b] for r,b in zip(A,cross)]+[cross+[squared]]
            gram=np.array([[float(q) for q in row] for row in exact])/(norms[:,None]*norms[None,:])
            multipliers=np.linalg.solve(gram,np.ones(11));raw=-n.T@multipliers;unit=raw/np.linalg.norm(raw)
            slopes=np.array([math.fsum(float(a)*float(d) for a,d in zip(row,unit)) for row in g]);normalized=slopes/norms
            require(np.max(slopes)<0 and abs(np.linalg.norm(unit)-1)<1e-12 and np.max(np.abs(gram@multipliers-1))<1e-8,'Explicit right-inverse strict11-row existence witness')
            # Mathematical witness only. No finite parameter packet or rollout
            # candidate is created, and this is not an optimized direction.
            path=root/'eleven_row_existence_witness_v1.npz'
            with path.open('xb') as f:np.savez_compressed(f,DC=unit[:24*65].reshape(24,65),AC=unit[24*65:].reshape(24,64))
            geometry.update(formula='d=-N.T*(N*N.T)^(-1)*1, normalize once. Existence witness only, not maximum-margin candidate.',
                normalized_Gram_condition=float(np.linalg.cond(gram)),physical_unit_slopes=slopes.tolist(),normalized_unit_slopes=normalized.tolist(),
                worst_normalized_descent=float(-normalized.max()),unit_witness_binding=file_binding(path),
                mathematical_witness_only=True,parameter_point_created=False,finite_quality_evaluated=False)
        bounded_json(root/'eleven_row_geometry_v1.json',geometry)
    result=dict(status='ONE_SOLOMON_NATIVE_NORMAL_SAVED_WITNESS_AND11_ROW_GEOMETRY_COMPLETE' if witness['consistent'] else 'ONE_SOLOMON_NORMAL_FINITE_WITNESS_UNRESOLVED_STOP',
        identity=p['identity'],cost_parity=dict(FP32=before['scalar'],CPU=native['error'],original_CPU=row['absolute_GT_errors_radians']['baseline']),
        saved_one_sided_witness=witness,new_gradient_L2=float(np.linalg.norm(new)),new_gradient_binding=w['gradient_binding'],geometry=geometry,
        existing_parameter_gradients_reused=10,new_parameter_VJPs=1,new_VJPs_in_CPU=0,cached_TRAIN_target_archive_parses=1,
        new_model_calls_in_CPU=0,new_direct_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        parameter_points_created=0,committed_updates=0,full_quality_evaluated=False,training_admitted=False,default_promotion=False,
        source_bindings=[file_binding(__file__),w['gradient_binding'],p['ten_registry_binding'],p['finite_original_readback_binding'],p['finite_witness_packet_binding']])
    bounded_json(root/'CPU_readback_v1.json',result);return result
