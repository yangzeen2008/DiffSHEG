# -*- coding: utf-8 -*-
"""Author readback of the actual published open-val bank and its cache rows."""
from pathlib import Path
import hashlib,importlib.util,json,sys,time
ROOT=Path(__file__).absolute().parents[1]
s=importlib.util.spec_from_file_location('e259_preparer',ROOT/'assets/prepare_e259_open_val_bank_r2.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
r=m.r;NS=m.NS;OUT=m.OUT;B=m.BANK_REL
def main():
    start=time.monotonic();import psutil,numpy as np,lmdb
    from scipy.spatial.transform import Rotation
    me=psutil.Process();peak=0
    def check():
        nonlocal peak
        peak=max(peak,me.memory_info().rss);assert peak<1<<30 and time.monotonic()-start<30
    p=m.load(NS+'/protocol_v1.json');card=m.load(B+'/bank/data_card.json');completion=m.load(B+'/bank/completion.json');receipt=m.load(B+'/supervisor_receipt.json');parent=m.load(NS+'/actual_parent_outcome_v1.json')
    assert receipt['completed'] and receipt['cleanup_verified'] and receipt['launch_count']==1 and receipt['worker_returncode']==0 and receipt['stop_reason'] is None and not receipt['budget_exceeded']
    assert not receipt['remaining_running'] and not receipt['remaining_zombie'] and receipt['native_owned_members_after_cleanup']==0 and not receipt['cleanup_errors'] and receipt['containment']=='windows_suspended_job'
    assert receipt['elapsed_seconds_before_terminal_seal']<60 and receipt['process_tree_peak_rss_bytes']<1<<30 and receipt['encoded_total_bytes_with_receipt']<32<<20
    assert parent['completed'] and parent['supervisor_binding']==r.snapshot(B+'/supervisor_receipt.json')['binding'] and parent['worker_returncode']==0
    identity=card['launch_identity'];assert identity['supervisor_pid']==receipt['owner']['pid'] and identity['supervisor_create_time']==receipt['owner']['create_time']
    ledger={x['pid']:x['create_time'] for x in receipt['owned_identities']}
    assert ledger[identity['redirector_pid']]==identity['redirector_create_time'] and ledger[identity['worker_pid']]==identity['worker_create_time']
    assert len(ledger)==len(receipt['owned_identities']) and len(ledger)<=256
    assert identity['redirector_pid']==receipt['worker_pid'] and identity['redirector_create_time']==receipt['worker_create_time']
    for x in p['sources']+p['inputs']:r.verify(x,check)
    assert r.identity(r.plain(ROOT/p['lmdb_path']))==p['lmdb_identity']
    assert card['clips']==p['clips'] and card['protocol_binding']==r.snapshot(NS+'/protocol_v1.json')['binding'] and completion['bank_binding']==card['bank_binding']
    assert r.snapshot(card['bank_binding']['path'])['binding']==card['bank_binding'] and r.snapshot(B+'/bank/data_card.json')['binding']==completion['data_card_binding']
    core=m.module('e175_core_readback','assets/development_condition_bank_v1.py');helper=m.module('e175_cache_readback','assets/prepare_development_condition_bank_v1.py')
    with np.load(ROOT/card['bank_binding']['path'],allow_pickle=False) as z:bank={k:z[k] for k in z.files}
    audited=core.validate_bank(bank,p['clips']);assert audited==card['array_audit']
    # A different SO(3) computation checks the frozen quaternion algebra.
    aa=bank['target_joined'][...,:141].astype(np.float64)*bank['aa_std'].astype(np.float64)+bank['aa_mean'].astype(np.float64)
    predicted=Rotation.from_rotvec(aa.reshape(-1,3));truth=Rotation.from_rotvec(bank['raw_gt_axis_angle'].reshape(-1,3))
    angles=np.rad2deg((predicted.inv()*truth).magnitude()).reshape(4,184,47)
    assert abs(float(angles.max())-audited['physical_gt']['maximum_rotation_error_deg'])<1e-10 and float(angles.max())<=1e-4
    face=bank['target_joined'][...,141:].astype(np.float64)*bank['face_std']+bank['face_mean'];face_error=float(np.max(np.abs(face-bank['raw_gt_face'])));assert face_error==audited['physical_gt']['maximum_face_abs_error']
    perclip=[dict(clip=x['clip'],maximum_rotation_deg=float(angles[i].max()),maximum_face_abs=float(np.max(np.abs(face[i]-bank['raw_gt_face'][i])))) for i,x in enumerate(p['clips'])]
    inputs={x['binding']['path']:x['binding'] for x in p['inputs']};expected={x['index']:x['row_sha256'] for x in p['expected_cache_rows']};entries=card['entries'];assert len(entries)==64
    env=lmdb.open(str((ROOT/p['lmdb_path']).parent),readonly=True,lock=False,create=False,readahead=False,max_readers=1);comparisons=[]
    try:
        with env.begin(write=False) as txn:
            assert txn.id()==card['lmdb_transaction_id'] and txn.stat()['entries']==4609
            for ci,clip in enumerate(p['clips']):
                for wi,index in enumerate(clip['window_indices']):
                    check();blob=txn.get(f'{index:05d}'.encode('ascii'));assert hashlib.sha256(blob).hexdigest()==expected[index];row=helper.cache_row(blob,clip['speaker'],np)
                    for key,value in dict(audio=row[2].astype(np.float32),mel=row[3].astype(np.float32),speaker=row[8].astype(np.int32),target=np.concatenate((row[1],row[4]),axis=-1).astype(np.float32)).items():assert core.bitwise_equal(bank[key][ci,wi],value)
                    entry=entries[ci*16+wi];assert entry['cache_index']==index and entry['row_sha256']==expected[index] and entry['clip']==clip['clip'] and entry['window_index']==wi
                    path=m.BASE+f'/val/aud_feat_cache/hubert_large_ls960_ft/{index:05d}.npy';assert entry['original_hubert']==inputs[path]
                    assert hashlib.sha256(bank['hubert'][ci,wi].tobytes()).hexdigest()==entry['resized_hubert_sha256']
                    comparisons.append(dict(index=index,audio_mel_speaker_target_bitwise_equal=True,resized_hubert_roundtrip_sha_equal=True))
    finally:env.close()
    legacy='bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/inputs.npz'
    with np.load(ROOT/legacy,allow_pickle=False) as z:
        for key in ('aa_mean','aa_std','face_mean','face_std','official_aa_mean','official_aa_std','official_face_mean','official_face_std'):assert core.bitwise_equal(z[key],bank[key])
    for x in p['sources']+p['inputs']:r.verify(x,check)
    assert r.identity(r.plain(ROOT/p['lmdb_path']))==p['lmdb_identity'] and 'torch' not in sys.modules
    report=dict(status='PASS_AUTHOR_PUBLISHED_OPEN_VAL_BANK_REVIEW',author_is_reviewer=True,independent_review=False,blocking_findings=[],source_snapshot=r.snapshot('assets/review_e259_open_val_bank_v1.py'),initial_review_source_snapshot=r.snapshot('assets/review_e259_open_val_bank_initial.py'),initial_review_note_binding=r.snapshot(NS+'/review_attempt1_v1.json')['binding'],owned_process_ledger_count=len(ledger),protocol_binding=r.snapshot(NS+'/protocol_v1.json')['binding'],bank_binding=card['bank_binding'],data_card_binding=r.snapshot(B+'/bank/data_card.json')['binding'],supervisor_binding=r.snapshot(B+'/supervisor_receipt.json')['binding'],published16_fields_validated=True,all64_cache_row_comparisons=comparisons,all64_resized_hubert_roundtrip_hashes_equal=True,all8_stats_bitwise_equal_original_train_bank=True,alternative_SO3_method='SciPy relative Rotation magnitude, all4x184x47',alternative_maximum_rotation_error_deg=float(angles.max()),maximum_face_abs_error=face_error,per_clip_physical_errors=perclip,supervisor_redirector_worker_identity_join_verified=True,LMDB_current_identity_and_transaction_unchanged=True,full_database_SHA_verified=False,validation_bank_prepared=True,GPU_execution_ready=False,GT_prefix_generation_authorized=False,model_calls=0,cuda_calls=0,optimizer_updates=0,generated_or_sealed_outputs_read=False,training_admission='NO_GO',peak_rss_bytes=peak,elapsed_seconds=time.monotonic()-start)
    check();print(json.dumps(dict(status=report['status'],binding=m.write('bank_author_review_v1.json',report),seconds=report['elapsed_seconds'],rotation_max_deg=report['alternative_maximum_rotation_error_deg'],face_max_abs=face_error)))
if __name__=='__main__':main()
