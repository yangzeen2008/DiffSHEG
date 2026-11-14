"""Independent saved-cotangent contraction and all-bandwidth witness readback."""
from pathlib import Path
import hashlib
import json
import math
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_joint_feature_kernel_20261025'
OLD=ROOT/'logs/c010_real_pair_endpoint_directions_20261025'
MET=ROOT/'logs/c010_conditional_energy_moments_20261025'
def read(p):return json.loads(p.read_text('utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=read(OUT/'frozen_plan_v1.json');r=read(OUT/'joint_kernel_admission_v1.json')
    for row in p['input_bindings']:
        f=Path(row['path']);assert f.stat().st_size==row['bytes'] and sha(f)==row['sha256']
    metrics=read(OLD/'corrected_v2/directional_result_v1.json')['rows'];moments=read(MET/'saved_pair_moment_result_v1.json')['rows']
    index={(x['draw'],x['arm'],x['kind'],x['scope']):j for j,x in enumerate(metrics)}
    bykey={x['key']:x for x in r['rows']};max_array=0.;max_dot=0.;decomposition=[]
    with np.load(OLD/'corrected_v2/endpoint_directions_and_metric_gradients_v1.npz',allow_pickle=False) as old,np.load(OUT/'joint_feature_cotangent_coefficients_v1.npz',allow_pickle=False) as saved:
        recomputed={};jacobians={}
        for i in (0,1):
            gradients=[]
            for k,row in enumerate(moments):
                d=row['draws'][i];j=index[i+1,row['arm'],row['kind'],row['scope']]
                scale=r['ordered_features'][k]['fixed_energy_scale']
                expected=1/math.pi**2 if row['kind']=='amplitude_abs_error' else (1/15)**6/(16*math.pi**2)
                assert scale==expected
                sign=math.copysign(1,d['signed_RMS_gap']) if row['kind']=='amplitude_abs_error' else 1
                gradients.append(2*d['original_RMS']*scale*sign*old[f'metric_gradient_{j:03}_{i+1}'])
            jac=np.stack(gradients);jacobians[i]=jac
            u=np.array(r['feature_vectors'][i]);y=np.array(r['target_vector']);other=np.array(r['feature_vectors'][1-i])
            for name,weights in [('A',u-y),('B',u-other)]:
                value=np.einsum('k,k...->...',weights,jac,optimize=False)
                max_array=max(max_array,float(np.max(np.abs(value-saved[f'{name}{i+1}']))))
                recomputed[name,i]=value
        assert max_array<1e-14
        for j,m in enumerate(metrics):
            i=m['draw']-1;g=old[f'metric_gradient_{j:03}_{i+1}'];row=bykey[m['key']]
            a=math.fsum(float(x)*float(y) for x,y in zip(g.flat,recomputed['A',i].flat))
            b=math.fsum(float(x)*float(y) for x,y in zip(g.flat,recomputed['B',i].flat))
            max_dot=max(max_dot,abs(a-row['a']),abs(b-row['b']))
            assert abs(a-row['a'])<1e-12 and abs(b-row['b'])<1e-12
        witness=bykey['draw2/right_arm/amplitude_abs_error/block5'];i=1
        g=old[f'metric_gradient_{index[2,"right_arm","amplitude_abs_error","block5"]:03}_2']
        for k,row in enumerate(moments):
            contraction=math.fsum(float(x)*float(y) for x,y in zip(g.flat,jacobians[i][k].flat))
            a=(r['feature_vectors'][i][k]-r['target_vector'][k])*contraction
            b=(r['feature_vectors'][i][k]-r['feature_vectors'][1-i][k])*contraction
            decomposition.append(dict(feature_index=k,kind=row['kind'],arm=row['arm'],scope=row['scope'],
                attraction_coefficient_contribution=a,repulsion_coefficient_contribution=b,
                same_underamplitude_feature=row['kind']=='amplitude_abs_error' and row['arm']=='right_arm' and row['scope']=='block5'))
    assert witness['a']+witness['coefficient_guard']<0<witness['b']-witness['coefficient_guard']
    assert r['optimistic_common_interval_z']['empty'] and r['critical_right_arm_block5_optimistic_interval_z']['empty']
    assert abs(math.fsum(x['attraction_coefficient_contribution'] for x in decomposition)-witness['a'])<1e-12
    assert abs(math.fsum(x['repulsion_coefficient_contribution'] for x in decomposition)-witness['b'])<1e-12
    own=next(x for x in decomposition if x['same_underamplitude_feature'])
    assert own['attraction_coefficient_contribution']>0 and own['repulsion_coefficient_contribution']>0
    other_attraction=math.fsum(x['attraction_coefficient_contribution'] for x in decomposition if not x['same_underamplitude_feature'])
    assert other_attraction < -own['attraction_coefficient_contribution']
    receipt=dict(status='JOINT_KERNEL_CONTRACTIONS_AND_ALL_POSITIVE_BANDWIDTH_WITNESS_PASS',
        arrays_reconstructed=4,metric_dot_products=128,max_coefficient_array_difference=max_array,max_metric_dot_difference=max_dot,
        witness_key=witness['key'],witness_attraction_coefficient=witness['a'],witness_repulsion_coefficient=witness['b'],
        coefficient_guard=witness['coefficient_guard'],witness_strictly_bad_for_all_finite_h_gt0=True,
        fixed_positive_finite_Gaussian_mixtures_also_have_positive_witness_slope=True,
        guard_is_numerical_sensitivity_not_a_physical_gradient_error_certificate=True,
        explanatory_decomposition_posthoc_not_new_weight_selection=True,
        own_feature_attraction_coefficient=own['attraction_coefficient_contribution'],other_features_attraction_coefficient=other_attraction,
        full_feature_decomposition=decomposition,bandwidth_values_evaluated=0,new_model_calls=0,new_autodiff_calls=0,
        new_model_VJPs=0,new_generated_motion=0,optimizer_updates=0,no_parameter_update_or_quality_improvement_claim=True)
    protected={
        'article/thesis_draft.md':'35f5e0aa4233a2fb225256a0556f4e19e29c68705f6bc8b5a210fdc87112e17a',
        'article/experiment_results.md':'b9f0f6141b2a0f67d5c7e5645df718cee95cb4817d47dc1fcb2e4daef7b5048f',
        'logs/c010_arm_eight_update_screen_20261025/actual_run/gate_result_inclusive_timing_v2.json':'b7e9e6dc116014a9838b3526fb5c3a29568efa97f437c3ec1c38e3e7739edbcf'}
    for f,h in protected.items():assert sha(ROOT/f)==h
    assert not any(n.split('.')[0] in ('torch','models','trainers','datasets') for n in sys.modules)
    receipt['original_inputs_articles_and_old_gate_unchanged']=True
    with (OUT/'completion_readback_v1.json').open('x',encoding='utf8') as f:json.dump(receipt,f,indent=2,allow_nan=False)
    print(json.dumps({k:receipt[k] for k in ('status','arrays_reconstructed','metric_dot_products','max_coefficient_array_difference','max_metric_dot_difference','witness_attraction_coefficient','witness_repulsion_coefficient','own_feature_attraction_coefficient','other_features_attraction_coefficient')},indent=2))
if __name__=='__main__':main()
