"""E140 independent saved-state and output verification; no model inference."""
from __future__ import annotations

import json
import numpy as np
import torch
import run_v5_hand_field_preservation_remote_v1 as r
import analyze_v5_late_lr_pair as a
import run_v5_memorization_benchmark as b
from v5_gesture_isolation_contract import is_gesture


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    protocol = read(r.OUT/'protocol.json')
    report = read(r.OUT/'report.json')
    assert report['status'] == 'COMPLETE_PENDING_OFFLINE_METRICS'
    assert r.sources() == protocol['source_hashes']
    assert r.cache_bindings() == protocol['cache_bindings']
    for name, expected in protocol['paired_hashes'].items():
        assert r.digest(r.PAIRED/name) == expected
    endpoint = report['endpoints']['gesture_only']
    assert r.digest(r.Path(endpoint['path'])) == endpoint['sha256']
    parent = torch.load(str(r.PARENT), map_location='cpu', mmap=True)
    state = torch.load(endpoint['path'], map_location='cpu', mmap=True)
    assert r.nested_hash(state['encoder']) == endpoint['model_sha256']
    assert r.nested_hash(state['opt_encoder']) == endpoint['adam_sha256']
    isolation = read(r.OUT/'gesture_only/isolation_final.json')
    names = isolation['optimizer_parameter_names']
    assert len(names) == 552
    frozen_tensors = 0
    for name, tensor in parent['encoder'].items():
        if not is_gesture(name):
            assert torch.equal(tensor, state['encoder'][name]), name
            frozen_tensors += 1
    for key, name in names.items():
        old = parent['opt_encoder']['state'][int(key)]
        new = state['opt_encoder']['state'][int(key)]
        assert old.keys() == new.keys()
        assert old['exp_avg'].shape == parent['encoder'][name].shape
        assert int(new['step']) == (2265 if is_gesture(name) else 1510)
        if not is_gesture(name):
            assert r.nested_hash(old) == r.nested_hash(new), name
    assert state['ep'] == 14 and state['total_it'] == 4515
    del parent, state
    logs = [json.loads(line) for line in (r.OUT/'gesture_only/training.jsonl').read_text().splitlines()]
    assert len(logs) == 1505
    step = 1510
    for offset, row in enumerate(logs):
        ei, i = divmod(offset, 301); epoch = ei+10
        count = min(128, 38468-i*128)
        div, update = r.accumulation_batch_plan(i, 38468, 128, 2, count)
        step += int(update)
        assert (row['epoch'],row['microbatch'],row['batch_count'],row['loss_divisor'],row['optimizer_step'],row['adam_step']) == (epoch,i,count,div,update,step)
        assert row['rng_seed'] == r.TRAIN_SEED+epoch*1000+i
        assert all(np.isfinite(value) for value in row['losses'].values())
    assert step == 2265
    assert read(r.OUT/'preservation_smoke.json')['status']=='PASS_NO_UPDATE'
    assert any(row['losses']['loss_hand_field_preservation']>0 for row in logs[2:])
    assert all(read(r.OUT/f'gesture_only/teacher_epoch_{epoch}.json')['status']=='PASS_EXACT' for epoch in range(10,15))
    assert read(r.OUT/'gesture_only/teacher_epoch_14.json')['calls']==1505
    smoke = read(r.OUT/'smoke.json')
    assert smoke['clipped_gradient_sha256'] == read(r.OUT/'base_smoke.json')['clipped_gradient_sha256']
    original_losses=read(r.OUT/'base_smoke.json')['losses']
    for new,old in zip(smoke['losses'],original_losses):
        assert new['loss_hand_field_preservation']==0
        assert {k:v for k,v in new.items() if k!='loss_hand_field_preservation'}==old
    assert read(r.OUT/'gesture_only/first_update.json')['clipped_gradient_sha256'] == smoke['clipped_gradient_sha256']
    assert read(r.OUT/'parent_replay.json')['status'] == 'PASS_RUNTIME_CHECK'
    assert report['elapsed_seconds'] <= r.TOTAL_SECONDS
    assert endpoint['training_seconds'] <= r.TRAIN_SECONDS
    assert report['evaluation']['gesture_only']['seconds'] <= r.EVAL_SECONDS
    assert r.digest(r.OUT/'evaluation_data.npz') == report['evaluation_data_sha256']
    bank = dict(np.load(r.OUT/'evaluation_data.npz', allow_pickle=False))
    with np.load(r.REFERENCE/'evaluation_data.npz', allow_pickle=False) as reference:
        for key in bank:
            np.testing.assert_array_equal(bank[key], reference[key])
    target = bank['target']
    assert target.shape == (5,20,34,192)
    predictions = {}
    models = {}
    for label, directory, stem in (('e9',r.OUT,'e9'),('all_parameters',r.PAIRED,'low_lr'),('isolated_control',r.ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_gesture_isolation_v3','gesture_only'),('gesture_only',r.OUT,'gesture_only')):
        predictions[label] = {}; models[label] = {}
        for mode in ('teacher','rolling'):
            path = directory/(stem+'_'+mode+'.npy')
            if label == 'isolated_control':
                assert r.digest(path) == protocol['isolation_control_hashes'][path.name]
            elif label != 'all_parameters':
                assert r.digest(path) == report['evaluation'][stem]['outputs'][mode]
            pred = np.load(path, allow_pickle=False)
            assert pred.shape == target.shape and np.isfinite(pred).all()
            expected = target[:,1:,:20] if mode == 'teacher' else pred[:,:-1,10:30]
            np.testing.assert_array_equal(pred[:,1:,:20], expected)
            predictions[label][mode] = pred
            first = b.score(pred[:,0], target[:,0], bank); first.pop('pass')
            models[label][mode] = {
                'global': a.metrics(pred,target,bank), 'first_window': first,
                'chains': [{'start':start,'metrics':a.metrics(pred[ci:ci+1],target[ci:ci+1],bank)}
                           for ci,start in enumerate(r.STARTS)]}
        np.testing.assert_array_equal(predictions[label]['teacher'][:,0], predictions[label]['rolling'][:,0])
    for mode in ('teacher','rolling'):
        np.testing.assert_array_equal(predictions['gesture_only'][mode][...,141:], predictions['e9'][mode][...,141:])
    # Gate constants are frozen in protocol before any E138 model update.
    gate_spec = protocol['relative_gates']
    improvement = 1-gate_spec['arm_pose_and_interior_jerk_each_improve_vs_e9_percent']/100
    tolerance = 1+gate_spec['per_clip_pose_jerk_finger_max_regression_percent']/100
    base = models['e9']['rolling']; candidate = models['gesture_only']['rolling']
    gates = {'face_exact': True}
    for key in ('arm_pose_rms_deg','arm_jerk'):
        gates[key+'_global_5pct_improvement'] = candidate['global'][key] <= base['global'][key]*improvement
    gates['boundary_jerk_not_worse'] = candidate['global']['boundary_arm_jerk'] <= base['global']['boundary_arm_jerk']
    for key in ('arm_speed_ratio','arm_excursion_ratio'):
        gates[key+'_distance_to_gt'] = abs(candidate['global'][key]-1) <= abs(base['global'][key]-1)
    for ci,(old,new) in enumerate(zip(base['chains'],candidate['chains'])):
        for key in ('arm_pose_rms_deg','arm_jerk','finger_pose_rms_deg','finger_jerk'):
            gates[f'clip{ci}_{key}_regression_cap'] = new['metrics'][key] <= old['metrics'][key]*tolerance
    gates['first_window_pose_regression_cap'] = candidate['first_window']['arm_pose_rms_deg'] <= base['first_window']['arm_pose_rms_deg']*(1+gate_spec['first_window_arm_pose_max_regression_percent']/100)
    gates['global_rolling_finger_pose_not_worse_vs_e9']=candidate['global']['finger_pose_rms_deg']<=base['global']['finger_pose_rms_deg']
    first_cap=1+gate_spec['per_clip_first_window_finger_pose_max_regression_percent']/100
    first_fingers=[]
    for ci,start in enumerate(r.STARTS):
        old=b.score(predictions['e9']['rolling'][ci,:1],target[ci,:1],bank)['finger_pose_rms_deg']
        new=b.score(predictions['gesture_only']['rolling'][ci,:1],target[ci,:1],bank)['finger_pose_rms_deg']
        gates[f'clip{ci}_first_window_finger_regression_cap']=new<=old*first_cap
        first_fingers.append({'start':start,'e9':old,'candidate':new})
    # GT activity strata are descriptive, not a post-hoc acceptance criterion.
    activity = []
    for ci,start in enumerate(r.STARTS):
        window_gt_speed = [b.score(target[ci,wi:wi+1],target[ci,wi:wi+1],bank)['gt_arm_speed'] for wi in range(20)]
        order = np.argsort(window_gt_speed, kind='stable')
        for level, indices in (('quiet',order[:5]),('active',order[-5:])):
            activity.append({'start':start,'level':level,'offsets':indices.tolist(),
                'models':{label:{k:v for k,v in b.score(modes['rolling'][ci,indices],target[ci,indices],bank).items() if k!='pass'}
                          for label,modes in predictions.items()}})
    result = {'status':'DEVELOPMENT_PASS_ONLY' if all(gates.values()) else 'DEVELOPMENT_FAIL_STOP',
        'gates':gates,'first_window_fingers':first_fingers,'models':models,'activity_descriptive_only':activity,
        'long_training_admitted':False,'sealed_outputs_read':False,
        'archived_comparison_scope':'E095/E138 are cross-hardware historical references; no fresh five-epoch E138 control was trained.',
        'scope':'Known100, five previously observed clips, four speakers, one seed; not independent confirmation or naturalness/diversity proof.'}
    r.write('summary.json',result)
    verification = {'status':'PASS','cpu_only':True,'model_calls':0,'optimizer_updates':0,
        'verified_microbatches':1505,'sample_visits':sum(x['batch_count'] for x in logs),
        'gesture_updates':755,'frozen_tensors_exact':frozen_tensors,
        'frozen_adam_exact':True,'face_values_exact':True,'new_endpoint_windows':200,'new_baseline_windows':200,'reused_output_windows':400,'teacher_epoch_state_checks':5,
        'parent_replay_windows':15,'main_run_seconds':report['elapsed_seconds'],
        'training_seconds':endpoint['training_seconds'],'source_unchanged':True}
    r.write('verification.json',verification)
    r.write('status.json',{'stage':'COMPLETE_VERIFIED_NOT_PRODUCTION','quality_decision':result['status'],
                          'active_training_or_sampling':False,'long_training_admitted':False})
    print(json.dumps({'decision':result['status'],'failed_gates':[k for k,v in gates.items() if not v],
        'rolling':{k:v['rolling']['global'] for k,v in models.items()},'verification':verification},indent=2))


if __name__ == '__main__':
    main()
