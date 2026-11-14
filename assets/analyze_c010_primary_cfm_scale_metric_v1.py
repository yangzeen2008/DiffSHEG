# -*- coding: utf-8 -*-
"""Read bound141 training standard deviations; define a fixed CFM metric.

No trajectory/target/checkpoint loading, neural imports, gradients or scoring.
Weights are a scientific candidate, never installed into a runtime here.
"""
import ast
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'logs/c010_C7_real_20261107_single_v1'
TRAIN=ROOT/'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train'
ACTIVE=ROOT/'logs/c010_C7_one_shot_activation_20261107_single_v1/active_plan_v1.json'
OUT=ROOT/'logs/c010_primary_cfm_scale_metric_CPU_20261107_v1'


def bind(p):
    p=Path(p).resolve();b=p.read_bytes()
    return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())


def read(p):
    assert p.stat().st_size<=2*1024*1024
    return json.loads(p.read_text(encoding='utf-8'))


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def dicts(obj):
    if isinstance(obj,dict):
        yield obj
        for v in obj.values():yield from dicts(v)
    elif isinstance(obj,list):
        for v in obj:yield from dicts(v)


def main():
    assert not OUT.exists()
    std_path=TRAIN/'axis_angle_std.npy'
    plan=read(ACTIVE)
    declarations=[r for r in dicts(plan) if r.get('path')==str(std_path) and 'sha256' in r and 'bytes' in r]
    assert declarations
    expected={k:declarations[0][k] for k in ('path','bytes','sha256')}
    assert all({k:r[k] for k in expected}==expected for r in declarations)
    stats_manifest=read(TRAIN/'axis_angle_stats_manifest.json')
    motion_manifest=read(TRAIN/'bvh_rot_cache_len34_stride10/motion_manifest.json')
    assert motion_manifest['axis_angle_std_floor']==.01
    assert stats_manifest['files']['axis_angle_std.npy']==expected['sha256'] if 'files' in stats_manifest else True
    source_paths=[ACTIVE,TRAIN/'axis_angle_stats_manifest.json',
        TRAIN/'bvh_rot_cache_len34_stride10/motion_manifest.json',
        RUN/'bound_sources/utils/training_safety.py',RUN/'bound_sources/datasets/beat.py',
        RUN/'bound_sources/trainers/ddpm_beat_trainer.py',
        ROOT/'paper-workbench/records/2026-09-25-v5-main-fm-physical-gradient-priority.md',
        ROOT/'paper-workbench/records/2026-10-25-c010-whitened-finite-learning-design.md',
        ROOT/'paper-workbench/records/2026-11-07-c010-c7-matched-risk-transfer.md']
    inputs=[bind(p) for p in source_paths]
    safety=(RUN/'bound_sources/utils/training_safety.py').read_text(encoding='utf-8')
    assert 'errors = (prediction - target).square()' in safety
    assert 'errors[..., :split_pos].sum(dim=-1)' in safety
    # Freeze this exact question and rule before opening the numerical std array.
    OUT.mkdir()
    save('question_and_rule_v1.json',dict(status='NEW_SCIENTIFIC_CANDIDATE_RULE_ONLY_NO_EXECUTION_AUTHORIZATION',
        question='Does the retained normalized CFM metric imply heterogeneous raw-axis-angle error weights?',
        candidate='Replace only141 gesture-channel unit weights by squared fixed training std, normalized to mean1.',
        formula='s=max(training_std,.01); w_j=s_j^2/mean_k(s_k^2)',
        expression='Keep original expression weights and192-channel denominator; no radian/expression unit pooling.',
        all_auxiliary_terms='Original nine-term A recipe retained; no auxiliary deletion or retuning.',
        no_weight_search=True,no_quality_feedback_for_weights=True,std_input_binding=expected,
        input_scope='One141-value training statistic only; no motion, GT, label, audio or checkpoint arrays.',
        model_execution_enabled=False,training_authorized=False,evaluation_authorized=False,queue=[]))
    assert bind(std_path)==expected
    raw=std_path.read_bytes()
    assert raw[:6]==b'\x93NUMPY' and raw[6:8]==b'\x01\x00'
    header_length=struct.unpack('<H',raw[8:10])[0]
    h=ast.literal_eval(raw[10:10+header_length].decode('ascii').strip())
    assert h==dict(descr='<f4',fortran_order=False,shape=(141,)),h
    payload=raw[10+header_length:];assert len(payload)==141*4
    original=list(struct.unpack('<141f',payload))
    assert all(math.isfinite(s) and s>=0 for s in original)
    scales=[max(s,.01) for s in original];squares=[s*s for s in scales]
    mean_square=math.fsum(squares)/141;weights=[s/mean_square for s in squares]
    assert all(w>0 and math.isfinite(w) for w in weights)
    assert math.isclose(math.fsum(weights),141,rel_tol=1e-14)
    ordered=sorted(weights);original_physical=[1/s for s in squares]
    result=dict(schema='c010_primary_cfm_fixed_scale_metric_v1',
        status='FIXED_METRIC_DEFINED_NO_QUALITY_SUPPORT_OR_RUNTIME_ADMISSION',
        std_binding=expected,std_floor=.01,coordinate_count=141,
        observed=dict(raw_std_min=min(original),raw_std_max=max(original),
            clamped_channels=sum(s<.01 for s in original),effective_std_min=min(scales),effective_std_max=max(scales),
            original_raw_coordinate_squared_error_weight_min=min(original_physical),
            original_raw_coordinate_squared_error_weight_max=max(original_physical),
            original_raw_coordinate_weight_ratio=max(original_physical)/min(original_physical),
            candidate_weight_min=min(weights),candidate_weight_median=ordered[70],candidate_weight_max=max(weights),
            candidate_mean=math.fsum(weights)/141,top14_weight_mass_fraction=math.fsum(ordered[-14:])/141),
        common_positive_physical_scale=mean_square,
        coordinate_rows=[dict(index=i,training_std=original[i],effective_std=scales[i],
            original_raw_coordinate_weight=original_physical[i],candidate_normalized_CFM_weight=weights[i]) for i in range(141)],
        identities=dict(original='sum_j e_normalized_j^2=sum_j e_raw_j^2/s_j^2',
            candidate='sum_j w_j*e_normalized_j^2=sum_j e_raw_j^2/mean(s^2)',
            primary_Bayes='For fixed SPD W and K=(state,t,visible conditions), risk decomposition is R_W(g)=R_W(m)+E[(g-m)^T W(g-m)], m=E[U|K].',
            qualifications=['Finite second moments and freely variable measurable field required.',
                'W is fixed after training-statistic preparation, not dependent on per-sample GT or semantic labels.',
                'Preserves primary CFM conditional mean, not necessarily the full nine-term optimum.',
                'Raw axis-angle Euclidean error is not SO(3) geodesic, angular jerk, amplitude or FK error.',
                'No guarantee for shared finite neural parameters, inherited Adam or finite-budget generation quality.',
                'Mean weight1 is not equal gradient norm, optimizer displacement or computation budget.',
                'Global normalized expression weight and denominator remain unchanged by definition.',
                'Existing optimizer-block whitening is a different intervention; no global novelty claimed.']),
        hypothesis='A different fixed primary regression geometry may improve finite-budget physical tradeoffs; current statistics alone do not establish it.',
        recommended_scope='Scientific feasibility review only; no runtime implementation, parameter step or model quality validation admitted.',
        execution_enabled=False,training_authorized=False,quality_evaluated=False,default_promotion=False,queue=[])
    assert bind(std_path)==expected
    assert all(bind(b['path'])==b for b in inputs)
    assert not any(n.split('.')[0] in ('torch','numpy','models','datasets','trainers') for n in sys.modules)
    inputs.append(expected)
    save('result_v1.json',result)
    save('completion_v1.json',dict(status=result['status'],input_bindings=inputs,inputs_unchanged=True,
        source_binding=bind(Path(__file__)),statistic_arrays_loaded=1,statistic_values_loaded=141,
        trajectory_label_audio_or_weight_arrays_loaded=0,model_calls=0,VJPs=0,parameter_updates=0,
        new_generation=0,new_motion_measurements=0,risk_or_quality_evaluator_calls=0,
        output_bindings=[bind(OUT/n) for n in ('question_and_rule_v1.json','result_v1.json')],queue=[]))
    print(json.dumps(dict(status=result['status'],observed=result['observed'],mean_square=mean_square,
        statistic_values=141,model_calls=0,updates=0,quality_evaluated=False),ensure_ascii=False))


if __name__=='__main__':main()
