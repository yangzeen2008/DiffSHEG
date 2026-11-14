"""Map existing fixed-metric coefficients to archived canonical joints.

No statistics recomputation, arrays, model imports, training or scoring.
"""
import ast
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
PRIOR=ROOT/'logs/c010_primary_cfm_scale_metric_CPU_20261107_v1'
RUN=ROOT/'logs/c010_C7_real_20261107_single_v1'
OUT=ROOT/'logs/c010_primary_scale_channel_map_CPU_20261107_v1'
ACTIVE=ROOT/'logs/c010_C7_one_shot_activation_20261107_single_v1/active_plan_v1.json'


def bind(p):
    p=Path(p).resolve();raw=p.read_bytes()
    return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(p):
    assert p.stat().st_size<2*1024*1024
    return json.loads(p.read_text(encoding='utf-8'))


def dicts(x):
    if isinstance(x,dict):
        yield x
        for v in x.values():yield from dicts(v)
    elif isinstance(x,list):
        for v in x:yield from dicts(v)


def save(name,value):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    assert not OUT.exists()
    old_result=PRIOR/'result_v1.json';old_completion=PRIOR/'completion_v1.json'
    result=read(old_result);completion=read(old_completion)
    assert bind(old_result) in completion['output_bindings']
    active=read(ACTIVE)
    protocol_binding=next(o['original_protocol'] for o in dicts(active) if 'original_protocol' in o)
    archive_binding=next(o['source_archive'] for o in dicts(active) if 'source_archive' in o)
    assert bind(protocol_binding['path'])==protocol_binding and bind(archive_binding['path'])==archive_binding
    protocol=read(Path(protocol_binding['path']))
    layout_path=RUN/'bound_sources/datasets/beat_bvh_layout.py'
    layout_binding=bind(layout_path);layout_text=layout_path.read_text(encoding='utf-8')
    layout_member='datasets/beat_bvh_layout.py'
    assert protocol['source_hashes'][layout_member]==layout_binding['sha256']
    with zipfile.ZipFile(archive_binding['path']) as archive:
        assert hashlib.sha256(archive.read(layout_member)).hexdigest()==layout_binding['sha256']
        preprocess_members=[n for n in archive.namelist() if n.endswith('preprocess_beat.py')]
    # Evaluate literal constants only, never import an archived module.
    literals={}
    for n in ast.parse(layout_text).body:
        if isinstance(n,ast.Assign):
            for target in n.targets:
                if isinstance(target,ast.Name) and target.id in (
                    'CANONICAL_SPINE_NECK_141_JOINTS','CANONICAL_SPINE_NECK_141_LAYOUT_ID'):
                    literals[target.id]=ast.literal_eval(n.value)
    joints=literals['CANONICAL_SPINE_NECK_141_JOINTS'];assert len(joints)==47
    manifest_path=ROOT/'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train/bvh_rot_cache_len34_stride10/motion_manifest.json'
    manifest=read(manifest_path)
    assert manifest['gesture_layout']==literals['CANONICAL_SPINE_NECK_141_LAYOUT_ID']
    arms={'RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand'}
    trunk={'Spine','Neck','Neck1'}
    mapped=[]
    for row in result['coordinate_rows']:
        i=row['index'];name=joints[i//3]
        group='arms' if name in arms else 'trunk_neck' if name in trunk else 'fingers'
        mapped.append(dict(row,joint=name,joint_index=i//3,axis_angle_component=('x','y','z')[i%3],group=group))
    assert len(mapped)==141
    groups={}
    for g,n in [('arms',24),('fingers',108),('trunk_neck',9)]:
        rows=[r for r in mapped if r['group']==g];assert len(rows)==n
        groups[g]=dict(coordinates=n,baseline_coefficient_mass_fraction=n/141,
            candidate_coefficient_mass_fraction=math.fsum(r['candidate_normalized_CFM_weight'] for r in rows)/141,
            exact_one_scale_components=sum(r['training_std']==1 for r in rows))
    ones=[r for r in mapped if r['training_std']==1]
    assert len(ones)==20 and all(r['group']=='fingers' for r in ones)
    assert math.isclose(math.fsum(g['candidate_coefficient_mass_fraction'] for g in groups.values()),1,abs_tol=1e-15)
    by_joint=defaultdict(list)
    for r in ones:by_joint[r['joint']].append(r['axis_angle_component'])
    assert len(by_joint)==16
    inputs=[bind(p) for p in [old_result,old_completion,PRIOR/'concentration_review_v1.json',ACTIVE,
        layout_path,manifest_path]]+[protocol_binding,archive_binding]
    answer=dict(schema='c010_primary_scale_channel_map_v1',
        status='DIRECT_SCALE_COMPENSATION_REMAINS_NOT_ADMITTED',layout_id=manifest['gesture_layout'],
        coefficient_mass_denominator='All141 gesture coefficients; expression outside this accounting.',
        groups=groups,exact_one_components=ones,exact_one_joint_components=dict(by_joint),all141=mapped,
        provenance=dict(checked_training_archive_preprocess_members=preprocess_members,
            archived_layout_matches_bound_protocol=True,
            pre_replacement_variance_or_replacement_flags_in_stats_manifest=False,
            historical_preprocessing_producer_identity_certified=False,
            all_twenty_static_or_placeholder_certified=False,
            limitation='Training source archive is not the statistics production archive; its missing member is not proof no other archive exists.'),
        inference=dict(concentration_is_in_fingers=True,
            coefficient_mass_is_not_loss_or_gradient_share=True,
            no_proof_this_explains_current_jitter=True,
            raw_coordinate_metric_identity_still_true=True,
            no_automatic_drop_axes_or_new_weights=True),
        decision='Do not train the direct std-squared compensation rule. Static-axis semantics remain unresolved; even if resolved, they do not establish a beneficial full-generation metric.',
        execution_enabled=False,training_authorized=False,quality_evaluated=False,queue=[])
    assert all(bind(b['path'])==b for b in inputs)
    assert not any(n.split('.')[0] in ('numpy','torch','models','datasets','trainers') for n in sys.modules)
    OUT.mkdir()
    save('result_v1.json',answer)
    save('completion_v1.json',dict(status=answer['status'],input_bindings=inputs,inputs_unchanged=True,
        source_binding=bind(Path(__file__)),mapped_coordinates=141,source_statistic_arrays_loaded=0,
        original_statistics_recomputed=False,motion_label_audio_or_weight_arrays_loaded=0,
        model_calls=0,VJPs=0,parameter_updates=0,new_generation=0,new_motion_measurements=0,
        risk_or_quality_evaluator_calls=0,queue=[],output_bindings=[bind(OUT/'result_v1.json')]))
    print(json.dumps(dict(status=answer['status'],groups=groups,exact_one_components=20,
        affected_joints=16,all_twenty_in_fingers=True,preprocess_members=preprocess_members,
        historical_producer_certified=False,model_calls=0,updates=0),ensure_ascii=False))


if __name__=='__main__':main()
