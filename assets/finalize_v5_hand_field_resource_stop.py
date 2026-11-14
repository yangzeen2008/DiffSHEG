"""Audit and close E140's resource failure without evaluating partial models."""
from pathlib import Path
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
OUT=BASE/'hand_field_preservation_v5'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    runs=[];prefix=[];main_seconds=0
    for version in (2,3,4,5):
        directory=BASE/f'hand_field_preservation_v{version}'
        protocol=read(directory/'protocol.json');status=read(directory/'status.json')
        assert status['stage']=='STOPPED'
        for name,digest in protocol['source_hashes'].items():assert sha(ROOT/name)==digest,name
        replay=read(directory/'parent_replay.json')
        assert replay['status']=='PASS_EXACT' and replay['generated_windows']==15
        rows=[]
        if (directory/'gesture_only/training.jsonl').exists():
            rows=[json.loads(line) for line in (directory/'gesture_only/training.jsonl').read_text().splitlines()]
            assert len(rows)==217
            assert sum(x['optimizer_step'] for x in rows)==108
            for i,row in enumerate(rows):
                assert row['epoch']==10 and row['microbatch']==i
                assert row['batch_count']==128 and row['rng_seed']==730925+i
                assert all(math.isfinite(v) for v in row['losses'].values())
            prefix.append(rows)
        if version>=3:
            probe=read(directory/'preservation_smoke.json')
            assert probe['status']=='PASS_NO_UPDATE' and probe['auxiliary_loss']>0 and probe['gesture_gradient_norm']>0
            assert probe['teacher_exact'] and probe['extra_optimizer_updates']==0
        if version>=4:
            smoke=read(directory/'smoke.json')
            assert smoke['status']=='PASS_DISCARDED'
            assert smoke['clipped_gradient_sha256']=='6e62da578085e1f08fcb4bfa3c4f7dd3ebb92ca5cc9d779650cafa7f42560b83'
            assert all(x['loss_hand_field_preservation']==0 for x in smoke['losses'])
            assert read(directory/'smoke_isolation.json')['status']=='PASS_EXACT'
            assert read(directory/'smoke_release.json')['allocated_mib']==64
        checkpoint=ROOT/f'checkpoints/beat/beat_FM_aa_principal_v5_hand_field_preservation_gesture_only_v{version}/model'
        assert not list(checkpoint.glob('*.tar'))
        assert not (directory/'gesture_only_teacher.npy').exists()
        assert not (directory/'gesture_only_rolling.npy').exists()
        main_seconds+=status['elapsed_seconds']
        runs.append({'version':version,'main_seconds':status['elapsed_seconds'],
            'completed_logged_microbatches':len(rows),'partial_branch_updates':sum(x['optimizer_step'] for x in rows),
            'sample_visits_in_completed_training_logs':sum(x['batch_count'] for x in rows),
            'discarded_smoke_updates':0 if version==2 else 1,
            'checkpoint_saved':False,'new_endpoint_windows':0,'parent_replay_windows':15,
            'status_sha256':sha(directory/'status.json'),'protocol_sha256':sha(directory/'protocol.json')})
    assert prefix[0]==prefix[1]
    assert read(OUT/'allocator_prefix_replay.json')['status']=='PASS_EXACT'
    assert main_seconds<3600
    result={'status':'RESOURCE_ADMISSION_FAIL_STOP','quality_decision':'NOT_EVALUATED_NO_ENDPOINT',
        'active_training_or_sampling':False,'long_training_admitted':False,'sealed_outputs_read':False,
        'retained_candidate_checkpoint':False,'completed_epochs':0,'runs':runs,
        'total_main_seconds':main_seconds,'completed_logged_partial_updates_across_abandoned_runs':216,
        'completed_logged_partial_sample_visits':55552,'discarded_smoke_updates':3,
        'new_endpoint_windows':0,'parent_replay_windows':60,'partial_prefix_exact_microbatches':217,
        'v5_stop_inactive_split_mib':read(OUT/'status.json')['memory_mib']['inactive_split_bytes.all.current'],
        'limits':'Candidate quality is unknown. Failed v4/v5 each performed108 abandoned updates; no saved endpoint or deployment changes. Baseline replay is not candidate evaluation. Source identities verified for all frozen run versions.',
        'next_work':'Separate numerical-equivalence and memory-pressure admission for activation recomputation or another explicitly bounded memory implementation, before another retained training attempt. No additional retry in this experiment.'}
    (OUT/'resource_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    completion={k:v for k,v in result.items() if k not in ('runs',)}
    completion['resource_audit_sha256']=sha(OUT/'resource_audit.json')
    (OUT/'completion.json').write_text(json.dumps(completion,indent=2),encoding='utf-8')
    print(json.dumps(completion,indent=2))


if __name__=='__main__':main()
