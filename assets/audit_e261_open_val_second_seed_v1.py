"""Author audit of complete own histories, real counts/closes and quality algebra."""
from pathlib import Path
import ast,importlib.util,json,math,time
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e256_runner',ROOT/'assets/probe_e261_open_val_second_seed_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def names(path,symbol):
    t=ast.parse((ROOT/path).read_bytes());return list(ast.literal_eval(next(n.value for n in t.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id==symbol for x in n.targets))))
def main():
    start=time.monotonic()
    import numpy as np
    p=r.load('protocol_v1.json');a=r.load('actual_outcome_v1.json');q=r.load('quality_metrics_v1.json');r.check_sources(p)
    assert a['status']=='PASS_STANDALONE_OWN_HISTORY_BRANCH_PAIR' and a['errors']==[] and len(a['results'])==2 and a['actual_counts']==dict(joint=3200,audio=6416,expression=6416,gesture=4800)
    arrays={};windows={};checks=[]
    for result in a['results']:
        variant=result['variant'];assert result['actual_counts']==p['cases'][variant]['expected_counts'] and result['completed_windows']==16
        assert result['model_hash_before']==result['model_hash_after']==p['encoder_sha256'] and result['optimizer_updates']==0 and not result['parameter_gradients_present']
        for key in ('output_binding','committed_binding'):assert r.snapshot(result[key]['path'])['binding']==result[key]
        x=np.load(ROOT/result['output_binding']['path'],allow_pickle=False);committed=np.load(ROOT/result['committed_binding']['path'],allow_pickle=False)
        assert x.shape==(4,16,34,192) and committed.shape==(4,180,192) and x.dtype==committed.dtype==np.float32
        assert np.array_equal(np.concatenate([x[:,0,:30]]+[x[:,wi,20:30] for wi in range(1,16)],axis=1),committed)
        for wi in range(1,16):assert np.array_equal(x[:,wi,:20],x[:,wi-1,10:30])
        windows[variant]=x;arrays[variant]=committed.astype(np.float64);intervals=result['window_intervals'];assert len(intervals)==16
        lines=[json.loads(raw) for raw in (r.OUT/f'windows_{variant}.jsonl').read_bytes().splitlines()];assert lines==intervals
        request=r.load(f'request_{variant}.json');descriptor=a['owner_descriptor']
        for wi,row in enumerate(intervals):
            assert row['window_index']==wi and row['seed']==p['seed']+wi and row['actual_counts']=={k:v//16 for k,v in result['actual_counts'].items()}
            st,en=row['start_sample'],row['end_sample'];assert st['tick']<en['tick']<request['case_deadline_tick']<=descriptor['owner_deadline_tick'] and en['tick']-st['tick']==row['sampling_ticks']
            assert all(st[k]==en[k]==descriptor[k] for k in ('backend','host_id','boot_id','frequency_hz')) and row['sampling_seconds']==row['sampling_ticks']/descriptor['frequency_hz']
            assert row['cache_referenced_unique_storage_bytes']==0 if variant=='reference' else row['cache_referenced_unique_storage_bytes']>0
        assert result['sampling_ticks']==sum(row['sampling_ticks'] for row in intervals) and result['sampling_seconds']==result['sampling_ticks']/descriptor['frequency_hz']
        assert result['chain_wall_seconds']==(result['chain_end_sample']['tick']-result['chain_start_sample']['tick'])/descriptor['frequency_hz']
        close=result['parent_popen_close'];assert close['physical_handle_closed'] and close['primary_failure'] is None and len(close['calls'])==8 and close['original_process']['pid']==result['pid'] and close['original_process']['returncode']==0
        assert close['calls'][3]['return_value']==0 and close['calls'][6]['return_value'] is True and close['calls'][7]['return_value']==0 and close['calls'][7]['last_error']==6
        checks.append(dict(variant=variant,all16_own_prefixes_verified=True,physical_Popen_close_verified=True,actual_counts=result['actual_counts'],sampling_seconds=result['sampling_seconds']))
    handoff_snapshot,handoff=r.checked_handoff(p);original=np.load(ROOT/handoff['output_snapshot']['binding']['path'],allow_pickle=False)
    assert np.array_equal(windows['reference'],original) and np.array_equal(windows['candidate'][...,141:],original[...,141:])
    assert a['results'][0]['fresh_original50_reference_created'] and not any(x['original_full_chain_bitwise_replayed'] for x in a['results'])
    assert r.load('request_candidate.json')['reference_handoff_binding']==handoff_snapshot['binding']
    assert np.array_equal(arrays['reference'][...,141:],arrays['candidate'][...,141:])
    assert [row['input_rng_sha256'] for row in a['results'][0]['window_intervals']]==[row['input_rng_sha256'] for row in a['results'][1]['window_intervals']]
    cleanup=a['owned_cleanup'];assert cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['job_close']['return_value']==1 and cleanup['failure_facts']==[]
    assert len(q['case_rows'])==24 and len(q['aggregate_rows'])==6 and q['support']==dict(clips=4,seeds=1,sequence_slots_per_variant=4,physical_generated_frames_per_variant=720,unique_GT_frames=720,GT_reused_across_seeds=False,GT_reused_across_variants=True,overlapping_windows_independent=False)
    bankrow=next(x for x in p['materials'] if x['role']=='bank')
    with np.load(ROOT/bankrow['binding']['path'],allow_pickle=False) as z:bank={k:z[k].astype(np.float64) for k in ('aa_mean','aa_std','face_mean','face_std','raw_gt_axis_angle','raw_gt_face')}
    joints=names('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS');facial=names('utils/deployment_contract.py','FACIAL_CHANNELS');arm=[i for i,n in enumerate(joints) if n in {s+b for s in ('R','L') for b in ('Shoulder','Arm','Arm1','Hand')}];mouth=[i for i,n in enumerate(facial) if n.startswith(('mouth','jaw'))]
    def quat(v):
        t=np.sqrt(np.sum(v*v,axis=-1));fac=np.full(t.shape,.5);np.divide(np.sin(t*.5),t,out=fac,where=t>0);return np.concatenate((v*fac[...,None],np.cos(t*.5)[...,None]),axis=-1)
    scopes=dict(complete180=(0,180),cold30=(0,30),continuation150=(30,180));audit_rows=[]
    def values(variant,ci,scope):
        lo,hi=scopes[scope];x=arrays[variant][ci,lo:hi];pose=(x[:,:141]*bank['aa_std']+bank['aa_mean']).reshape(hi-lo,47,3)[:,arm];gt=bank['raw_gt_axis_angle'][ci,lo:hi].reshape(hi-lo,47,3)[:,arm]
        angle=2*np.arccos(np.clip(np.abs(np.sum(quat(pose)*quat(gt),axis=-1)),0,1));delta=(x[:,141:]*bank['face_std']+bank['face_mean']-bank['raw_gt_face'][ci,lo:hi])[:,mouth]
        return angle.ravel(),delta.ravel()
    def compare(label,stats,angles,delta):
        rms=math.degrees(math.sqrt(math.fsum(float(x*x) for x in angles)/len(angles)));rmse=math.sqrt(math.fsum(float(x*x) for x in delta)/len(delta));matched=int(np.count_nonzero(angles<.5))
        assert abs(rms-stats['pose']['arm']['pose_rms_deg'])<1e-9 and abs(rmse-stats['face']['mouth_jaw']['rmse'])<1e-12 and matched==stats['pose']['arm']['pck_matched_count']
        audit_rows.append(dict(label=label,arm_RMS_deg=rms,mouth_RMSE=rmse,pck_matched_count=matched))
    for row in q['case_rows']:
        angles,delta=values(row['variant'],p['clips'].index(row['clip']),row['scope']);compare(dict(variant=row['variant'],clip=row['clip'],scope=row['scope']),row['statistics'],angles,delta)
    for row in q['aggregate_rows']:
        pairs=[values(row['variant'],ci,row['scope']) for ci in range(4)];compare(dict(variant=row['variant'],scope=row['scope'],aggregate=True),row['statistics'],np.concatenate([x[0] for x in pairs]),np.concatenate([x[1] for x in pairs]))
    assert [x['variant'] for x in a['results']]==['reference','candidate']
    assert all(x['parent_case_scope']==p['parent_case_scope'] for x in a['results'])
    for result in a['results']:
        st,en=result['parent_case_start_sample'],result['parent_case_end_sample'];freq=a['owner_descriptor']['frequency_hz']
        assert st['tick']<result['chain_start_sample']['tick']<result['chain_end_sample']['tick']<en['tick']<a['owner_descriptor']['owner_deadline_tick']
        assert result['parent_case_ticks']==en['tick']-st['tick'] and result['parent_case_seconds']==result['parent_case_ticks']/freq
        assert all(st[k]==en[k]==a['owner_descriptor'][k] for k in ('backend','host_id','boot_id','frequency_hz'))
        assert result['parent_case_start_sample']==r.load(f"request_{result['variant']}.json")['case_start_sample']
    assert a['results'][0]['parent_case_end_sample']['tick']<a['results'][1]['parent_case_start_sample']['tick']
    assert r.sampling_core_AST('assets/probe_e257_second_seed_v1.py')==r.sampling_core_AST('assets/probe_e261_open_val_second_seed_v1.py')
    baseline=r.load('preservation_v1.json')
    for row in baseline['protected']+p['sources']+list(p['history_inputs'].values()):r.verify(row)
    assert time.monotonic()-start<30
    report=dict(status='PASS_AUTHOR_COMPLETE_BRANCH_PAIR_AUDIT',author_is_reviewer=True,independent_review=False,blocking_findings=[],chain_checks=checks,alternative_formula_rows=audit_rows,method='direct rotvec-to-quaternion dot angles plus Python math.fsum',
        source_snapshot=r.snapshot('assets/audit_e261_open_val_second_seed_v1.py'),actual_binding=r.snapshot(r.NS+'/actual_outcome_v1.json')['binding'],quality_binding=r.snapshot(r.NS+'/quality_metrics_v1.json')['binding'],
        parent_case_endpoints_verified=True,sampling_core_AST_unchanged=True,reference_handoff_binding=handoff_snapshot['binding'],fresh_original50_reference_created=True,old_train_replay_used=False,complete_candidate_expression_bitwise_preserved=True,protected_files=len(baseline['protected']),protected_raw_and_id5_unchanged=True,elapsed_seconds=time.monotonic()-start,model_calls=0,cuda_calls=0,optimizer_updates=0,numerical_tolerances=dict(arm_deg=1e-9,mouth_RMSE=1e-12,pck_count_exact=True),formal_margin='NOT_SET',training_admission='NO_GO')
    print(json.dumps(dict(status=report['status'],binding=r.save('actual_self_review_v1.json',report),formula_rows=len(audit_rows))))
if __name__=='__main__':main()
