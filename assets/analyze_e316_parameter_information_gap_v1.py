# -*- coding: utf-8 -*-
"""CPU full-coordinate orthogonal component of the real regional parameter normal."""
from pathlib import Path
import hashlib,json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
NS='logs/e316_parameter_information_gap_20261016';OUT=ROOT/NS
SOURCE='assets/analyze_e316_parameter_information_gap_v1.py'
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,sort_keys=True,allow_nan=False)
    return c.snapshot(NS+'/'+name)['binding']
def main():
    c.framework_free();c.require(not OUT.exists(),'Fresh true-parameter information gap audit');start=time.monotonic()
    paths={'proposal':'logs/e305_restoration_proposal_20261015/proposal_review_v1.json',
        'group_worker':'logs/e305_restoration_physical_20261015/worker_result_v1.json',
        'region_worker':'logs/e311_single_region_cost_20261015/worker_result_v1.json',
        'region_review':'logs/e311_single_region_cost_20261015/author_review_v1.json',
        'prior_failure':'logs/e315_left_finger_failure_20261016/author_review_v1.json',
        'no_GPU_decision':'logs/e314_first_basis_batch_20261015/execution_decision_v1.json'}
    proposal=read(paths['proposal']);group=read(paths['group_worker']);region=read(paths['region_worker']);review=read(paths['region_review']);prior=read(paths['prior_failure'])
    groups=proposal['groups'];lookup={x['label']:x for x in group['gradient_maps']};maps=region['gradient_maps']+[lookup[g] for g in groups]
    c.require(group['named_layout']==region['named_layout'] and group['phase_receipts'][-1]['temporary_anchor_hash']==region['phase_receipts'][-1]['temporary_anchor_hash'],'Actual native maps share every parameter coordinate and anchor')
    c.require(prior['classification']=='FULL_REGION_ALREADY_INCREASES_TO_FIRST_ORDER' and review['over_tolerance_coordinates']==0,'Real prior regional map and actual first-order failure')
    inputs={role:c.snapshot(path) for role,path in paths.items()}
    sources=[c.snapshot(SOURCE)]
    protected=[c.snapshot(path) for path in ('models/transformer.py','models/flow_matching.py','trainers/ddpm_beat_trainer.py','article/thesis_draft.md','article/thesis_draft_2026-10-16_left_finger_first_order.md')]
    for item in list(inputs.values())+sources+protected:c.verify(item)
    for item in maps:c.require(c.snapshot(item['binding']['path'])['binding']==item['binding'],'Original full native Float64 map binding')
    OUT.mkdir();save('CPU_plan_v1.json',dict(status='FROZEN_FULL_PARAMETER_ORTHOGONAL_INFORMATION_AUDIT',inputs=inputs,sources=sources,protected=protected,
        maps=[{k:v for k,v in m.items() if k in ('label','binding','named_digest')} for m in maps],
        CPU_seconds=180,CPU_RSS_bytes=2<<30,parameter_coordinates=156042224,parameter_tensors=552,
        numerical_rank_rel=1e-12,scalar_abs=1e-10,scalar_rel=1e-8,
        rule='Project existing full regional normal onto span of six existing grouped merit normals; stream the orthogonal residual, no parameter proposal or new numerical model points',
        normalization_only_preconditions_same_linear_span=True,no_new_loss_weight_or_step=True,
        new_GPU_calls=0,new_parameter_VJPs=0,new_parameter_points=0,new_parameter_solutions=0,new_updates=0))
    os.environ['OPENBLAS_NUM_THREADS']='1';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'))
    import numpy as np,psutil
    process=psutil.Process();peak=0
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);c.require(time.monotonic()-start<180 and peak<2<<30,'CPU180sec/2GiB native-file analysis only')
    G=np.asarray(proposal['full_Gram_matrix'],dtype=np.float64)[:6,:6]
    cross=np.array([next(x['regional_merit_gradient_inner_product'] for x in prior['per_group_composition'] if x['group']==g) for g in groups])
    norm2=review['map_reviews'][0]['squared_norm'];D=np.sqrt(np.diag(G));R=G/np.outer(D,D)
    c.require(G.shape==(6,6) and np.isfinite(G).all() and np.all(D>0) and np.allclose(G,G.T,atol=1e-10,rtol=1e-8),'Original complete six-map Gram, not output-layer Gram')
    eig6=np.linalg.eigvalsh(R);c.require(eig6[0]>1e-12*eig6[-1],'Actual six-parameter-normal span numerically independent')
    scaled_cross=cross/D
    z=np.linalg.solve(R,scaled_cross);z_check=np.linalg.lstsq(R,scaled_cross,rcond=1e-12)[0]
    coefficients=z/D;coefficients_check=z_check/D
    c.require(np.allclose(z,z_check,atol=1e-10,rtol=1e-8),'Two linear algebra paths for same gradient projection')
    projected_norm2=float(cross@coefficients);schur=norm2-projected_norm2
    corr7=np.eye(7);corr7[:6,:6]=R;corr7[:6,6]=scaled_cross/math.sqrt(norm2);corr7[6,:6]=corr7[:6,6]
    eig7=np.linalg.eigvalsh(corr7);c.require(eig7[0]>1e-12*eig7[-1] and schur>0,'Actual regional normal adds an independent seventh parameter row')
    hashes=[hashlib.sha256() for _ in maps];handles=[(ROOT/m['binding']['path']).open('rb') for m in maps]
    norms=[];regional_dots=[[],[]];group_dots=[[] for _ in groups];group_squares=[[] for _ in groups];cross_parts=[[] for _ in groups]
    coordinates=0;finite_nonzero=0;projection_path_error=0.
    try:
        for item in region['named_layout']:
            for h in hashes:h.update(item['name'].encode());h.update(str(tuple(item['shape'])).encode())
            for offset in range(0,item['count'],65536):
                budget();n=min(65536,item['count']-offset);values=[np.fromfile(f,dtype=np.float64,count=n) for f in handles]
                c.require(all(v.size==n and np.isfinite(v).all() for v in values),'All eight actual native map chunks complete and finite')
                residual=values[0].copy();control=values[1].copy()
                for coefficient,other,g in zip(coefficients,coefficients_check,values[2:]):residual-=coefficient*g;control-=other*g
                projection_path_error=max(projection_path_error,float(np.abs(residual-control).max()))
                c.require(np.isfinite(residual).all(),'Every projected residual coordinate finite')
                norms.append(float(residual@residual));finite_nonzero+=int(np.count_nonzero(residual))
                for terms,a in zip(regional_dots,values[:2]):terms.append(float(a@residual))
                for i,g in enumerate(values[2:]):group_dots[i].append(float(g@residual));group_squares[i].append(float(g@g));cross_parts[i].append(float(values[0]@g))
                for h,v in zip(hashes,values):h.update(memoryview(v).cast('B'))
                coordinates+=n
        c.require(all(f.read(1)==b'' for f in handles),'Every original full map EOF')
    finally:
        for f in handles:f.close()
    c.require(coordinates==156042224 and all(h.hexdigest()==m['named_digest'] for h,m in zip(hashes,maps)),'All original complete names/shapes/coordinate digests')
    residual_norm2=math.fsum(norms);a_dot=[math.fsum(v) for v in regional_dots];group_dot=[math.fsum(v) for v in group_dots]
    c.require(finite_nonzero>0 and residual_norm2>0 and math.isclose(residual_norm2,schur,abs_tol=1e-10,rel_tol=1e-8)
        and all(math.isclose(v,schur,abs_tol=1e-10,rel_tol=1e-8) for v in a_dot),'Full-coordinate nonzero Schur component and both real regional pullbacks')
    orthogonality=[]
    for i,g in enumerate(groups):
        c.require(math.isclose(math.fsum(group_squares[i]),G[i,i],abs_tol=1e-10,rel_tol=1e-8)
            and math.isclose(math.fsum(cross_parts[i]),cross[i],abs_tol=1e-10,rel_tol=1e-8),'Archived full Gram diagonal and regional cross products reverified')
        tolerance=1e-10+1e-8*D[i]*math.sqrt(residual_norm2)
        c.require(abs(group_dot[i])<=tolerance,'Actual residual orthogonal to each old grouped parameter normal')
        orthogonality.append(dict(group=g,dot=group_dot[i],tolerance=tolerance))
    decision=read(paths['no_GPU_decision']);c.require(not decision['GPU_execution_authorized'] and not (ROOT/'logs/e314_first_basis_batch_20261015/run_consumed_v1.json').exists(),'CPU-only choice preserved')
    for row in list(inputs.values())+sources+protected:c.verify(row,budget)
    budget();report=dict(status='PASS_INDEPENDENT_REGIONAL_PARAMETER_COMPONENT_FULL_COORDINATES_ONLY',region='left_fingers/0:60',
        source_binding=c.snapshot(SOURCE)['binding'],CPU_plan_binding=c.snapshot(NS+'/CPU_plan_v1.json')['binding'],
        parameter_coordinates=coordinates,native_gradient_coordinates_reviewed=8*coordinates,
        original_six_merit_parameter_Gram=G.tolist(),regional_cross_products=cross.tolist(),regional_norm_squared=norm2,
        numerical_normalized_six_eigenvalues=eig6.tolist(),numerical_normalized_seven_eigenvalues=eig7.tolist(),
        actual_parameter_row_rank_six=6,actual_parameter_row_rank_with_region=7,all42_parameter_rank_claim=False,
        projection_coefficients_of_gradient_only={g:float(x) for g,x in zip(groups,coefficients)},
        projected_gradient_norm_squared=projected_norm2,schur_complement=schur,streamed_residual_norm_squared=residual_norm2,
        residual_squared_norm_fraction=residual_norm2/norm2,residual_nonzero_coordinates=finite_nonzero,
        original_region_bank_dot_residual=a_dot[0],original_region_direct_dot_residual=a_dot[1],
        complete_native_orthogonality_checks=orthogonality,maximum_absolute_group_dot=max(map(abs,group_dot)),
        two_projection_solve_path_max_coordinate_difference=projection_path_error,
        implication='Six old grouped linear responses cannot determine regional linear response; adding the regional row gives numerical row rank7 for known seven conditions',
        same_group_linear_response_family='For symbolic t, m_i dot(delta+t*r)=m_i dot delta, while a dot(delta+t*r)=a dot delta+t*||r||^2',
        arbitrary_seven_linear_response_rhs_numerically_attainable=True,
        nonlinear_feasibility_or_finite_quality_claim=False,all42_constraint_feasibility_claim=False,
        original_negative_squared_merit_target_NOT_finite_feasibility=True,
        diagnostic_gradient_residual_evaluated_in_stream=True,full_residual_vector_file_written=False,
        new_parameter_solutions=0,new_parameter_points=0,new_GPU_calls=0,new_VJPs=0,new_updates=0,
        no_new_loss_weight_or_step_selected=True,old_quality_STOP=True,quality='NOT_EVALUATED',training_admitted=False,independent_review=False,
        CPU_seconds=time.monotonic()-start,CPU_peak_RSS_bytes=peak)
    print(json.dumps(dict(status=report['status'],schur=schur,residual_fraction=report['residual_squared_norm_fraction'],max_group_dot=report['maximum_absolute_group_dot'],binding=save('author_review_v1.json',report))))
if __name__=='__main__':main()
