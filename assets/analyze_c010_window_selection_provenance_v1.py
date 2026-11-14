"""Read authenticated source, cache manifests and original build log, no arrays."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import time

R=Path(__file__).resolve().parents[1]
P=R/'logs/c010_window_selection_provenance_JSON_20261109_v1'
def sha(b):return hashlib.sha256(b).hexdigest()
def bind(q):
    b=q.read_bytes();return dict(path=str(q),bytes=len(b),sha256=sha(b))
def main():
    start=time.monotonic();P.mkdir(exist_ok=False)
    def save(n,v):
        with(P/n).open('x',encoding='utf-8')as f:json.dump(v,f,indent=2,allow_nan=False)
    save('scope.json',dict(question='Did authenticated cache production actually exclude motion-dependent34-frame windows?',
        permitted='Original build log and source/config/protocol plus bound motion/HuBERT/temporal manifests and prior source-provenance protocol',
        prohibited='Arrays,GT/weights,raw audio/BVH scans,cache rebuild,production imports/execution,model/gradients/physical/Q/remote',
        variance_counterexample='Algebraic filter semantics only; not an action-quality example'))
    parent=R/'logs/c010_shared_audio_receiver_CPU_20261109_v1/plan.json'
    plan=json.loads(parent.read_text('utf-8'));spec=plan['spec'];inputs=[bind(parent)]
    source=R/'logs/c010_longer_training_support_source_JSON_20261109_v1/archived_source_text/datasets/beat.py.txt'
    frozen=json.loads((source.parents[2]/'source_and_metadata_bindings.json').read_text('utf-8'))
    member=next(x for x in frozen['archived_members']if x['member']=='datasets/beat.py')
    assert bind(source)['sha256']==member['sha256']
    proto=R/'bvh_output/root_motion_validation/principal_v5_temporalA/audio_brow_baseline_v1/protocol.json'
    old=json.loads(proto.read_text('utf-8-sig'));inputs.append(bind(proto))
    assert old['source_hashes']['datasets/beat.py']==member['sha256']
    logfile=R/'logs/build_beat_4english_15_141_sync_v3_principal_v4.log'
    assert bind(logfile)['sha256']==old['input_hashes'][logfile.relative_to(R).as_posix()]
    log=logfile.read_text('utf-8');inputs.extend([bind(logfile),bind(source)])
    src=source.read_text('utf-8');tree=ast.parse(src)
    motion=next(x for x in tree.body if isinstance(x,ast.ClassDef)and x.name=='MotionPreprocessor')
    get=next(x for x in motion.body if isinstance(x,ast.FunctionDef)and x.name=='get')
    calls={x.func.attr for x in ast.walk(get)if isinstance(x,ast.Call)and isinstance(x.func,ast.Attribute)}
    assert 'check_pose_diff'in calls and 'check_static_motion'not in calls and 'check_spine_angle'not in calls
    excerpts=[]
    for x in ast.walk(tree):
        if isinstance(x,ast.FunctionDef)and x.name in ['_motion_manifest_payload','_sample_from_clip','cache_generation','get','check_pose_diff','check_static_motion','check_spine_angle']:
            excerpts.append(dict(name=x.name,start=x.lineno,stop=x.end_lineno,source=ast.get_source_segment(src,x)))
    assert 'diff = np.std(self.skeletons)'in src and 'self.disable_filtering = False'in src
    save('source_excerpts.json',excerpts)
    manifests={}
    for b in spec['cache_manifests']:
        q=Path(b['path']);assert bind(q)==b;inputs.append(b)
        split='train'if'/train/'in q.as_posix()else'val'
        manifests[split,'motion'if q.name=='motion_manifest.json'else'hubert']=json.loads(q.read_text('utf-8'))
    rows=[];results=[];summary=[]
    train_end=log.index('Prepared BEAT train motion cache')
    val_end=log.index('Prepared BEAT val motion cache')
    excerpts_log=[]
    for split,section in [('train',log[:train_end]),('val',log[train_end:val_end])]:
        mm=manifests[split,'motion'];hm=manifests[split,'hubert']
        temporal=Path(spec['cache_root'])/split/'temporal_alignment_manifest.json'
        tm=json.loads(temporal.read_text('utf-8'));payload=dict(tm);payload.pop('manifest_id')
        assert sha(json.dumps(payload,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8'))==tm['manifest_id']==mm['temporal_manifest_id']
        inputs.append(bind(temporal))
        if split=='train':assert bind(temporal)['sha256']==old['input_hashes'][temporal.relative_to(R).as_posix()]
        names=re.findall(r'Building cache for Pose\s+(\S+)\s+----',section)
        counts=[int(n)for n in re.findall(r'(\d+) clips is expected with stride 10',section)]
        assert names==[x['clip']for x in tm['clips']] and len(names)==len(counts)==tm['clip_count']
        logged_samples=[int(x)for x in re.findall(r'no\. of samples: (\d+)',section)]
        excluded=[int(x)for x in re.findall(r'no\. of excluded samples: (\d+)',section)]
        assert logged_samples==[mm['sample_count']] and excluded==[0]
        offset=0
        for x,n in zip(tm['clips'],counts):
            F=x['target_frames'];end=F//15*15;expected=max(0,(end-34)//10+1)
            assert n==expected
            last=(n-1)*10+34 if n else 0
            rows.append(dict(split=split,clip=x['clip'],target_frames=F,whole_second_endpoint=end,
                expected_grid_windows=n,logged_expected_grid_windows=n,first_cache_index=offset,last_cache_index_exclusive=offset+n,
                stride_grid_union_frames=last,uncovered_tail_frames=F-last,
                expected_grid_not_array_verified_sample_mapping=True))
            offset+=n
        assert offset==mm['sample_count']==hm['sample_count']
        assert mm['cache_id']==hm['source_motion_cache_id']
        subset=[x for x in rows if x['split']==split]
        results.append(dict(split=split,clips=tm['clip_count'],cache_id=mm['cache_id'],grid_windows=offset,
            motion_manifest_windows=mm['sample_count'],hubert_manifest_windows=hm['sample_count'],logged_excluded_windows=0,
            temporal_source_trimmed_clips=tm['trimmed_clip_count'],temporal_source_skipped_clips=tm['skipped_clip_count'],
            target_frames=sum(x['target_frames']for x in subset),grid_union_frames=sum(x['stride_grid_union_frames']for x in subset),
            uncovered_tail_frames=sum(x['uncovered_tail_frames']for x in subset),
            maximum_uncovered_tail_frames=max(x['uncovered_tail_frames']for x in subset)))
    for i,line in enumerate(log.splitlines(),1):
        if re.search(r'no\. of (?:excluded )?samples:|Prepared BEAT (?:train|val) motion cache',line):
            excerpts_log.append(dict(line=i,text=line))
    save('build_log_summary_lines.json',excerpts_log)
    with(P/'all_468_clip_grid_counts.csv').open('x',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    assert len(rows)==468
    save('source_and_metadata_bindings.json',dict(inputs=inputs,original_dataset_member=member,source=bind(Path(__file__)),
        no_prior_regression_features_labels_or_model_outputs_read=True))
    save('filter_semantics.json',dict(called_filter='check_pose_diff: std over all entries of rawEuler window,threshold.02 before degree-to-radian conversion',
        not_called_from_get=['check_static_motion','check_spine_angle'],
        decomposition='Var_flat(x_tj)=mean_j Var_t(x_tj)+Var_j(mean_t x_tj)',
        stationary_can_pass='Two rawEuler channels constant+1/-1 over time: temporal variance0,flattened std1>.02',
        moving_can_fail='All channels vary between+0.01/-0.01 with zero mean: temporal variance>0,flattened std.01<.02',
        stored_mean_pose_reference_argument_unused_by_check_pose_diff=True,not_a_pure_temporal_motion_amplitude_filter=True,
        original_build_disable_filtering_flag_not_logged=True,no_actual_rejection_to_attribute=True))
    save('result.json',dict(status='COMPLETE_ACTUAL_CACHE_WINDOW_SELECTION_REVIEW_NO_MOTION_WINDOW_REMOVAL_OBSERVED',
        H_MOTION_FILTER_REMOVED_LEGAL34_GRID_WINDOWS_IN_CURRENT_TRAIN_OR_VAL=False,
        H_CALLED_FILTER_IS_PURE_TEMPORAL_VARIANCE=False,
        source_default_filter_enabled=True,actual_builder_flag='UNKNOWN;not required to infer zero observed removals',
        split_results=results,scope='The aligned temporal-manifest clip set and declared34/stride10 grid; not raw original corpus completeness',
        accepted_per_window_array_identity_not_reverified=True,train_selection_prior_reconstruction_reused=True,
        remaining_selection=['Temporal alignment/tail trim before grid','Whole-second floor and incomplete final34frame grid tail','Overlap and prefix/position-dependent training exposure'],
        root_cause_or_quality_improvement=False,original_quality_and_UNKNOWNs='PRESERVED',
        new_arrays_models_gradients_physical_Q_remote=0,analysis_seconds=time.monotonic()-start))
    assert time.monotonic()-start<10
    save('analysis_manifest.json',dict(files=[bind(q)for q in sorted(P.rglob('*'))if q.is_file()]))
    print(json.dumps(dict(status='ACTUAL_FILTER_REMOVAL_HYPOTHESIS_REFUTED_ON_ALIGNED_GRID',splits=results)))
if __name__=='__main__':main()
