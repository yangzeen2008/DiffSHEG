# -*- coding: utf-8 -*-
"""CPU raw-gradient review and explicit old/new full-training contract bridge."""
from pathlib import Path
import ast,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
NS=ROOT/'logs/e266_saved_endpoint_vjps_20261013'
OLD='logs/rollout_component_diagnostic_remote_20261011/collected_v1/run/component_evidence'
BASE_PROTO='bvh_output/root_motion_validation/principal_v5_temporalA/rollout_component_diagnostic_v1/base_e162/base_e161/protocol.json'


def bind(path):
    path=Path(path)
    if not path.is_absolute():path=ROOT/path
    raw=path.read_bytes()
    return dict(path=path.relative_to(ROOT).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,data):
    path=NS/name;assert not path.exists()
    path.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf8')


def prepare():
    p=json.loads((NS/'protocol_v1.json').read_bytes())
    old=json.loads((ROOT/BASE_PROTO).read_bytes())
    paths=[str(NS/'protocol_v1.json'),str(NS/'actual_outcome_v1.json'),
        str(NS/'cpu_leaf_gradients_v1.npz'),str(NS/'gpu_leaf_gradients_v1.npz'),
        str(NS/'worker_cpu_result.json'),str(NS/'worker_gpu_result.json'),BASE_PROTO,OLD+'/diagnostic_report.json',
        'logs/rollout_component_diagnostic_remote_20261011/component_review_summary_v1.json',
        'logs/rollout_component_diagnostic_remote_20261011/component_independent_review_v1.json',
        'logs/e263_training_inference_contract_20261013_r2/train_supplement_v1.npz',
        'bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/inputs.npz',
        'assets/audit_e266_saved_endpoint_bridge_v1.py', 'assets/run_v5_rollout_stage0.py',
        'trainers/ddpm_beat_trainer.py','models/flow_matching.py','utils/prefix_conditioning.py',
        'utils/rollout_combination_gpu_runtime.py','utils/rollout_stage0_runtime.py','datasets/beat_bvh_layout.py']
    rows=[bind(path) for path in paths]
    for path in ('assets/run_v5_rollout_stage0.py','trainers/ddpm_beat_trainer.py','models/flow_matching.py','utils/prefix_conditioning.py',
        'utils/rollout_combination_gpu_runtime.py','utils/rollout_stage0_runtime.py'):
        assert bind(path)['sha256']==old['source_bindings'][path]
    save('review_protocol_v1.json',dict(status='FROZEN_CPU_ALL_LEAF_ARRAYS_AND_CONTRACT_REVIEW',materials=rows,
        endpoint_source_materials=[x['binding'] for x in p['materials']],raw_old_parameter_arrays_read=False,
        observations_from_old_review_not_new_parameter_VJPs=True,observed_seconds_budget=30,
        model_calls=0,cuda_calls=0,optimizer_updates=0,independent_review=False,training_authorized=False))
    print('FROZEN_E266_CPU_ARRAY_AND_CONTRACT_REVIEW')


def evidence(path,function,class_name=None):
    raw=(ROOT/path).read_text(encoding='utf8');tree=ast.parse(raw)
    container=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==class_name).body if class_name else tree.body
    n=next(n for n in container if isinstance(n,ast.FunctionDef) and n.name==function)
    return dict(path=path,function=function,first_line=n.lineno,last_line=n.end_lineno,source=ast.get_source_segment(raw,n))


def review():
    import time
    import numpy as np
    started=time.monotonic();q=json.loads((NS/'review_protocol_v1.json').read_bytes());p=json.loads((NS/'protocol_v1.json').read_bytes())
    for row in q['materials']+q['endpoint_source_materials']:assert bind(row['path'])==row
    outcome=json.loads((NS/'actual_outcome_v1.json').read_bytes())
    assert outcome['status']=='COMPLETE_CPU_GPU_ENDPOINT_VJP_ISOLATION' and not outcome['errors']
    assert outcome['owned_cleanup']['job_empty'] and outcome['owned_cleanup']['job_close']['closed'] and not outcome['owned_cleanup']['failure_facts']
    layout_tree=ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_bytes())
    names=ast.literal_eval(next(n.value for n in layout_tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    reviews=[]
    for label in ['cpu','gpu']:
        report=json.loads((NS/f'worker_{label}_result.json').read_bytes())
        with np.load(NS/f'{label}_leaf_gradients_v1.npz',allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        assert set(arrays)==set(p['components'])|{'joint','reference'}
        assert all(x.shape==(1,60,192) and x.dtype==np.float32 and np.isfinite(x).all() for x in arrays.values())
        replay=None
        for component in p['components']:
            term=(arrays[component]*np.float32(.125)).astype(np.float32)
            replay=term.copy() if replay is None else (replay+term).astype(np.float32)
        assert np.array_equal(replay,arrays['reference'])
        diff=np.abs(arrays['joint'].astype(np.float64)-replay.astype(np.float64))
        allowed=p['gradient_atol']+p['gradient_rtol']*np.abs(replay.astype(np.float64));fail=diff>allowed
        assert int(fail.sum())==report['comparison']['over_tolerance']
        assert int(np.count_nonzero(replay!=arrays['joint']))==report['comparison']['bitwise_different']
        assert float(diff.max())==report['comparison']['maximum_abs_difference']
        failed=[]
        for idx in np.flatnonzero(fail):
            frame,channel=divmod(int(idx),192)
            contributions={k:float(arrays[k].ravel()[idx])*.125 for k in p['components']}
            failed.append(dict(flat_index=int(idx),frame=frame,normalized_channel=channel,
                joint=names[channel//3] if channel<141 else None,axis=('x','y','z')[channel%3] if channel<141 else None,
                reference=float(replay.ravel()[idx]),joint_VJP=float(arrays['joint'].ravel()[idx]),
                absolute_difference=float(diff.ravel()[idx]),allowed=float(allowed.ravel()[idx]),
                weighted_endpoint_contributions=contributions,
                endpoint_component_cancellation_ratio=sum(abs(x) for x in contributions.values())/abs(float(replay.ravel()[idx]))))
        if label=='cpu':assert not report['cuda_initialized']
        else:assert report['cuda_initialized']
        assert report['model_calls']==report['parameter_vjps']==report['optimizer_updates']==0 and report['endpoint_VJPs']==9
        actual=next(x for x in outcome['results'] if x['device']==label)
        assert all(actual[k]==v for k,v in report.items()) and actual['parent_popen_close']['physical_handle_closed']
        reviews.append(dict(device=label,coordinates=11520,reference_array_replayed_bitwise=True,
            over_tolerance=int(fail.sum()),bitwise_different=report['comparison']['bitwise_different'],
            max_abs_difference=float(diff.max()),failures=failed,groups=report['comparison']['groups'],
            original_GPU_endpoint_scalar_differences=report['old_scalar_differences']))
    old=json.loads((ROOT/BASE_PROTO).read_bytes());old_report=json.loads((ROOT/OLD/'diagnostic_report.json').read_bytes())
    summary=json.loads((ROOT/'logs/rollout_component_diagnostic_remote_20261011/component_review_summary_v1.json').read_bytes())
    old_review=bind('logs/rollout_component_diagnostic_remote_20261011/component_independent_review_v1.json')
    assert old_review['sha256']==summary['source_review_sha256'] and old_review['bytes']==summary['source_review_bytes']
    assert old['cases'][0]==old_report['case']==p['case']
    assert old_report['gates']['gradient.original_total']['matches']
    assert not old_report['gates']['gradient.rollout_weighted']['matches'] and not old_report['gates']['gradient.total']['matches']
    assert all(old_report['gates'][name]['matches'] for name in ['generated_bitwise','entry_bitwise','b1_bitwise','original_loss_exact','endpoint_losses_exact','field_counts_exact','state_unchanged'])
    old_bank_path=next(x['binding']['path'] for x in p['materials'] if x['role']=='bank')
    new_bank_path='bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/inputs.npz'
    with np.load(ROOT/old_bank_path,allow_pickle=False) as z:old_bank={k:z[k].copy() for k in ('aa_mean','aa_std','face_mean','face_std','speaker','target','sem')}
    with np.load(ROOT/new_bank_path,allow_pickle=False) as z:new_bank={k:z[k].copy() for k in ('aa_mean','aa_std','face_mean','face_std','speaker','target')}
    with np.load(ROOT/'logs/e263_training_inference_contract_20261013_r2/train_supplement_v1.npz',allow_pickle=False) as z:sem=z['sem'].copy()
    stat_results={key:bool(np.array_equal(old_bank[key],new_bank[key])) for key in ('aa_mean','aa_std','face_mean','face_std')}
    assert all(stat_results.values()) and sem.shape==new_bank['target'].shape[:3]
    save('source_bridge_evidence_v1.json',[evidence('assets/run_v5_rollout_stage0.py','cfm_diagnostic_losses'),
        evidence('trainers/ddpm_beat_trainer.py','forward','DDPMTrainer_beat'),evidence('trainers/ddpm_beat_trainer.py','backward_G','DDPMTrainer_beat')])
    bridge=dict(status='INPUT_NORMALIZATION_AND_TRUE_CFM_SOURCE_BRIDGE_CONFIRMED_NO_CASE_EQUIVALENCE_CLAIM',
        normalization_stats_bitwise_equal=stat_results,
        old_CFM_batch=dict(source_index=0,window_indices=[0,1,2,3],clip=old['cases'][0]['clip_id'],
            speaker_id=int(old_bank['speaker'][0,0,0]),target_shape=list(old_bank['target'][0,:4].shape),sem_shape=list(old_bank['sem'][0,:4].shape),
            training_condition='Original trainer-generated stochastic0.2 cold/0.8 GT-known mixture',RNG_seed=144123+1000000),
        recent_CFM_batch=dict(source_indices=[0,1,2,3],window_index=0,speaker_ids=new_bank['speaker'][:,0,0].tolist(),
            target_shape=list(new_bank['target'][:,0].shape),sem_shape=list(sem[:,0].shape),
            training_condition='Explicit cold or known20 diagnostic extremes; not the same stochastic batch',RNG_seed=263123),
        sem_available_for_new_bank_adapter=True,new_bank_replaces_old_frozen_case=False,
        old_original_parameter_gate=dict(matches=True,coordinates=156042224,parameter_tensors=552),
        old_auxiliary_parameter_gate=dict(matches=False,failed_coordinates_from_prior_review=154961,parameter_tensors=552),
        failure_domain='Weighted rollout VJP and total; original, output, scalar, B1 and state gates pass',
        BN_safe_replay_does_not_explain_old_failure=True)
    save('training_branch_bridge_v1.json',bridge)
    for row in q['materials']+q['endpoint_source_materials']:assert bind(row['path'])==row
    assert time.monotonic()-started < q['observed_seconds_budget']
    save('author_review_v1.json',dict(status='COMPLETE_AUTHOR_RAW_ENDPOINT_REVIEW_AND_TRAIN_BRANCH_BRIDGE',
        reviews=reviews,bridge_binding=bind(NS/'training_branch_bridge_v1.json'),
        source_evidence_binding=bind(NS/'source_bridge_evidence_v1.json'),gradient_arrays_fully_reviewed=True,
        independent_review=False,CPU_model_calls=0,cuda_calls=0,new_parameter_VJPs=0,optimizer_updates=0,
        old_full_RK4_gradient_gates_complete='0/2 unchanged',quality='NOT_EVALUATED',training_authorized=False,
        scope_limit='One same saved cold trajectory; localGPU one output coordinate fails before model. Does not map to all154961 old parameter failures or identify a specific CUDA operator.',
        elapsed_seconds=time.monotonic()-started))
    print(json.dumps(dict(status='COMPLETE_E266_RAW_REVIEW_AND_SOURCE_BRIDGE',reviews=[dict(device=r['device'],over_tolerance=r['over_tolerance']) for r in reviews],stats_equal=stat_results)))


if __name__=='__main__':
    assert len(sys.argv)==2 and sys.argv[1] in ('--prepare','--review')
    prepare() if sys.argv[1]=='--prepare' else review()
