"""Bounded metadata-only inventory; no cached arrays or generated/sealed outputs."""
from pathlib import Path
import importlib.util,json,time
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e257_runner',ROOT/'assets/probe_e257_second_seed_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
BASE='data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4'
def main():
    start=time.monotonic();r.framework_free();rows={};bindings=[]
    for split in ('train','val'):
        for key,suffix in (('alignment','temporal_alignment_manifest.json'),('motion','bvh_rot_cache_len34_stride10/motion_manifest.json'),('audio','aud_feat_cache/hubert_large_ls960_ft/manifest.json'),('stats','axis_angle_stats_manifest.json')):
            path=BASE+'/'+split+'/'+suffix;info=r.snapshot(path);assert info['binding']['bytes']<1<<20;rows[(split,key)]=json.loads((ROOT/path).read_bytes());bindings.append(info)
    train={x['clip'] for x in rows[('train','alignment')]['clips']};val={x['clip'] for x in rows[('val','alignment')]['clips']};overlap=sorted(train&val)
    motion=rows[('val','motion')];audio=rows[('val','audio')]
    report=dict(status='METADATA_ONLY_OPEN_VALIDATION_INPUT_INVENTORY',input_snapshots=bindings,source_snapshot=r.snapshot('assets/inventory_e257_validation_inputs_v1.py'),train_clip_count=len(train),val_clip_count=len(val),train_val_clip_id_overlap=overlap,
        val_alignment_split=rows[('val','alignment')]['split'],val_layout=rows[('val','alignment')]['gesture_layout'],val_trimmed_clip_count=rows[('val','alignment')]['trimmed_clip_count'],val_audio_sample_count=audio['sample_count'],val_audio_source_motion_cache_id=audio['source_motion_cache_id'],val_motion_manifest_keys=sorted(motion),
        stats_manifest_file_hashes_equal=rows[('train','stats')]['files']==rows[('val','stats')]['files'],motion_sample_count=motion.get('sample_count'),motion_cache_id=motion.get('cache_id',motion.get('motion_cache_id')),
        cache_arrays_decoded=False,raw_GT_decoded=False,generated_or_sealed_outputs_read=False,validation_bank_prepared=False,per_clip_source_and_alignment_audit_complete=False,
        existing_validation_selection_history_not_audited=True,no_unseen_test_or_generalization_claim=True,model_calls=0,cuda_calls=0,optimizer_updates=0,elapsed_seconds=time.monotonic()-start)
    assert report['elapsed_seconds']<10
    print(json.dumps(dict(status=report['status'],binding=r.save('open_validation_input_inventory_v1.json',report),train_clips=len(train),val_clips=len(val),clip_overlap=len(overlap),val_audio_windows=audio['sample_count'],stats_hashes_equal=report['stats_manifest_file_hashes_equal'],motion_keys=sorted(motion))))
if __name__=='__main__':main()
