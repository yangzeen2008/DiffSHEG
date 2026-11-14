"""Two actual normal projections replace only the original three-row certificate."""
from fractions import Fraction as F
from pathlib import Path
import math
import numpy as np
from utils.c010_es_owned_process import require,bounded_json,file_binding,Identity
from utils.c010_range_finite_readback_v1 import read


def run(p,root):
    from utils.c010_certificate_left_cost_v1 import numpy_cost
    from utils.c010_arm_zero_update_pipeline import _verify_arrays
    from assets.screen_c010_two_direction_reachability_v1 import solve
    root=Path(root);w=read(root/'worker_result_v1.json');token=read(root/'owner_token_v1.json');exit=read(root/'worker_owner_receipt_v1.json')
    require(w['protocol_sha256']==token['protocol_sha256'] and w['attempt_nonce']==token['nonce'] and w['fields']==4800 and w['model_parameter_VJPs']==2
        and w['all_states_unchanged'] and w['committed_updates']==w['parameter_perturbations']==0
        and exit['return_code']==0 and not exit['kernel_job_remaining'] and not Identity(**exit['child']).alive(),'Both immutable workers complete before CPU target-cache read')
    delta=[]
    for key in ('old_packet_binding','new_packet_binding'):
        b=p[key];require(file_binding(b['path'])==b,'Frozen old and new displacements')
        with np.load(b['path'],allow_pickle=False) as z:
            delta.append(np.concatenate([(z['plus_'+k].astype(np.float64)-z['baseline_'+k].astype(np.float64)).ravel() for k in ('DC','AC')]))
    old=read(p['old_readback_binding']['path']);new=read(p['new_readback_binding']['path']);observations=[];witnesses=[];projection_map={}
    for row,record in zip(p['cohort'],w['records']):
        i=row['index'];folder=root/f'cost_{i:02d}';cw=read(record['worker_binding']['path']);generation=read(record['generation_binding']['path'])
        require(cw['protocol_sha256']==token['protocol_sha256'] and cw['attempt_nonce']==token['nonce'] and cw['fields']==2400 and cw['model_parameter_VJPs']==1
            and generation['identity']==row['identity'] and generation['source_parameter_hash']==p['expected_original_parameter_hash'] and generation['same_point_forward_exact'],'One same-point graph per named source')
        b=generation['arrays_binding'];require(file_binding(b['path'])==b,'Complete new graph arrays')
        with np.load(b['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        require(_verify_arrays(arrays,np)==generation['protection'],'Saved graph history and protection')
        b=row['baseline_generation_binding'];require(file_binding(b['path'])==b,'Original baseline hash')
        with np.load(b['path'],allow_pickle=False) as z:require(set(z.files)==set(arrays) and all(np.array_equal(z[k],v) for k,v in arrays.items()),'All34 baseline arrays independently equal')
        b=row['target_archive_binding'];require(file_binding(b['path'])==b,'Original exposed target cache')
        with np.load(b['path'],allow_pickle=False) as z:native=numpy_cost(arrays['candidate_committed'],z['target'],z['mean'],z['std'],row['cost_span'])
        before=read(folder/'cost_before_VJP_v1.json');expected=[]
        for scored in (old,new):
            source=next(x for x in scored['source_results'] if x['identity']==row['identity'])
            metric=next(x for x in source['native_rows'] if [x['start'],x['stop']]==row['cost_span'] and x['group']=='left_arm')
            require(abs(native['error']-metric['absolute_GT_errors_radians']['baseline'])<1e-12,'Original native scalar unchanged')
            expected.append(metric['plus_error_change'])
        require(abs(native['error']-before['scalar'])<2e-6,'FP32 differentiable cost matches unchanged original scalar')
        b=record['gradient_binding'];require(file_binding(b['path'])==b,'New complete normal archive')
        with np.load(b['path'],allow_pickle=False) as z:blocks=[z[k].copy() for k in ('DC','AC')]
        require([x.shape for x in blocks]==[(24,65),(24,64)] and all(np.isfinite(x).all() for x in blocks),'Complete finite3096 normal')
        g=np.concatenate([x.astype(np.float64).ravel() for x in blocks]);gf=[F.from_float(float(v)) for v in g]
        exact=[sum((a*F.from_float(float(b)) for a,b in zip(gf,d)),F(0)) for d in delta]
        projection_map[row['cost_key']]=exact
        tau=p['numeric_gate']['tau_absolute']+p['numeric_gate']['tau_relative']*native['error'];pair=[]
        for k,(prediction,observed) in enumerate(zip(exact,expected)):
            predicted=float(prediction);limit=2*tau+.1*abs(predicted)
            pair.append(dict(direction_index=k,predicted=predicted,observed=observed,absolute_error=abs(predicted-observed),limit=limit,
                resolved=abs(predicted)>20*tau,consistent=abs(predicted-observed)<=limit,
                kind='EXISTING_ONE_SIDED_RESPONSE_NOT_NEW_CENTRAL_DIFFERENCE'))
        witnesses.extend(pair);observations.append(dict(index=i,key=row['cost_key'],identity=row['identity'],span=row['cost_span'],
            native_parity=dict(FP32=before['scalar'],CPU=native['error']),gradient_binding=b,gradient_L2=float(np.linalg.norm(g)),
            exact_projections=[str(x) for x in exact],finite_witnesses=pair))
    supported=all(x['resolved'] and x['consistent'] for x in witnesses)
    certificate=None
    if supported:
        original=read(p['screen_binding']['path'])['systems']['all76_hybrid'];keys={x['key'] for x in original['result']['certificate']['support']}
        rows=[]
        for row in original['rows']:
            if row['key'] not in keys:continue
            current=dict(row)
            if row['key'] in projection_map:
                current.update(A=str(projection_map[row['key']][0]),B=str(projection_map[row['key']][1]),origin='new_complete_parameter_normal')
            else:require(row['key']=='Lawrence_range' and row['origin']=='known_saved_gradient_projection','Only unchanged real range row')
            rows.append(current)
        require(len(rows)==3 and len(projection_map)==2,'Only original certificate rows, all now actual measured normals')
        certificate=dict(rows=rows,result=solve(rows),scope='Original two-dimensional saved-displacement plane and original gates in saved-gradient linear model only; no full-space or finite-quality statement.')
        bounded_json(root/'three_real_rows_plane_v1.json',certificate)
    result=dict(status='TWO_TRUE_NORMALS_AND_REAL_THREE_ROW_PLANE_VERIFICATION_COMPLETE' if supported else 'TWO_NORMALS_FINITE_WITNESS_UNRESOLVED_STOP',
        new_parameter_VJPs=2,observations=observations,all_four_saved_response_checks_passed=supported,
        real_three_row_certificate=certificate,plane_linear_feasible=certificate['result']['feasible'] if certificate else None,
        full3096_parameter_space_feasibility='UNKNOWN_NOT_TESTED',new_candidate_or13_row_direction_created=False,
        new_model_calls_in_CPU=0,new_AD_in_CPU=0,cached_TRAIN_target_archive_parses=2,new_direct_label_payload_reads=0,development_label_payload_reads=0,sealed_label_payload_reads=0,
        committed_updates=0,training_admitted=False,full_quality_evaluated=False,
        source_bindings=[file_binding(__file__),file_binding(root/'worker_result_v1.json'),p['screen_binding'],p['old_packet_binding'],p['new_packet_binding']]+[o['gradient_binding'] for o in observations])
    bounded_json(root/'CPU_readback_v1.json',result);return result
