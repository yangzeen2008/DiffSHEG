"""Stdlib byte audit of separate modal prefixes, corners and real resource close."""
from pathlib import Path
import ast,importlib.util,json
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e254_runner',ROOT/'assets/probe_e254_modality_history_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def npy(path,shape):
    raw=(ROOT/path).read_bytes();r.require(raw[:8]==b'\x93NUMPY\x01\x00','Original NPY v1')
    length=int.from_bytes(raw[8:10],'little');header=ast.literal_eval(raw[10:10+length].decode('ascii'))
    r.require(header==dict(descr='<f4',fortran_order=False,shape=shape),'Original float32 C-layout')
    payload=raw[10+length:];size=4
    for dim in shape:size*=dim
    r.require(len(payload)==size,'Exact payload length');return payload
def main():
    r.framework_free();p=r.load('protocol_v1.json');a=r.load('actual_outcome_v1.json');q=r.load('modality_history_metrics_v1.json');r.check_sources(p)
    r.require(a['status']=='PASS_MODALITY_HISTORY_GENERATION' and a['errors']==[] and a['field_calls']==400 and len(a['results'])==4,'All four actual cells')
    references={int(s):npy(x['binding']['path'],(4,16,34,192)) for s,x in p['history_inputs'].items()};corners={int(s):npy(x['binding']['path'],(4,34,192)) for s,x in p['corner_inputs'].items()}
    frame_bytes=192*4;pose_bytes=141*4;stride=34*frame_bytes;checks=[];outputs={}
    for case,result in zip(p['cases'],a['results']):
        ph,fh=case['pose_history_steps'],case['face_history_steps'];label=f'{ph}_{fh}'
        r.require(result['steps']==25 and result['seed']==144130 and result['pose_history_steps']==ph and result['face_history_steps']==fh and result['window_index']==7,'Exact ordered cell')
        b=result['output_binding'];r.require(r.snapshot(b['path'])['binding']==b,'Raw actual output binding');output=npy(b['path'],(4,34,192));outputs[(ph,fh)]=output
        pose_exact=[];face_exact=[]
        for ci in range(4):
            po=[];fa=[]
            for t in range(20):
                src=(ci*16+7)*stride+t*frame_bytes;dst=ci*stride+t*frame_bytes
                po.append(output[dst:dst+pose_bytes]==references[ph][src:src+pose_bytes]);fa.append(output[dst+pose_bytes:dst+frame_bytes]==references[fh][src+pose_bytes:src+frame_bytes])
            pose_exact.append(all(po));face_exact.append(all(fa))
        r.require(all(pose_exact) and all(face_exact),'All four exact mixed pose/face histories')
        if ph==fh:r.require(output==corners[ph] and result['corner_bitwise_verified'],'Entire original E253 corner bytes')
        request=r.load(f'request_{label}.json');start,end=result['start_sample'],result['end_sample'];descriptor=a['owner_descriptor']
        r.require(start['tick']<end['tick']<request['case_deadline_tick']<=descriptor['owner_deadline_tick'],'Original QPC endpoints')
        r.require(end['tick']-start['tick']==result['sampling_ticks'] and result['sampling_ticks']/descriptor['frequency_hz']==result['sampling_seconds'],'Raw QPC arithmetic')
        r.require(all(start[k]==end[k]==descriptor[k] for k in ('backend','host_id','boot_id','frequency_hz')),'Original clock domain')
        r.require(result['actual_field_calls']==100 and result['input_rng_sha256']==p['reference_rng_sha256'],'Actual NFE and previous CUDA RNG')
        r.require(result['model_hash_before']==result['model_hash_after']==p['encoder_sha256'] and result['optimizer_updates']==0 and not result['parameter_gradients_present'],'Same encoder and no updates')
        close=result['parent_popen_close'];r.require(close['physical_handle_closed'] and close['primary_failure'] is None and len(close['calls'])==8,'Original Popen close ledger')
        r.require(close['original_process']['pid']==result['pid'] and close['original_process']['returncode']==0 and close['calls'][3]['return_value']==0 and close['calls'][6]['return_value'] is True and close['calls'][7]['return_value']==0 and close['calls'][7]['last_error']==6,'Original physical worker handle close')
        if ph!=fh:r.require(start['tick']>max(x['end_sample']['tick'] for x in a['results'][:2]),'Original corner samples precede mixed cells')
        checks.append(dict(pose_history_steps=ph,face_history_steps=fh,pose_exact_all_four=pose_exact,face_exact_all_four=face_exact,original_corner_equal=output==corners[ph] if ph==fh else None,actual_field_calls=100,worker_pid=result['pid']))
    invariant=[]
    for ci,clip in enumerate(p['clips']):
        for fh in (50,25):
            selected=lambda blob:b''.join(blob[ci*stride+t*frame_bytes+pose_bytes:ci*stride+(t+1)*frame_bytes] for t in range(20,34))
            exact=selected(outputs[(50,fh)])==selected(outputs[(25,fh)])
            ref=next(x for x in q['face_invariance_checks'] if x['clip']==clip and x['fixed_face_history_steps']==fh)
            r.require(exact==ref['raw_expression_bytes_identical'],'CPU invariance verdict equals raw-byte result')
            invariant.append(dict(clip=clip,fixed_face_history_steps=fh,unknown_expression_bytes_equal=exact,frames=[20,34]))
    r.require(q['face_invariance_all_passed']==all(x['unknown_expression_bytes_equal'] for x in invariant),'Actual source consistency verdict')
    r.require(len(q['cell_rows'])==16 and len(q['channel_rows'])==816 and len(q['joint_rows'])==752 and len(q['contrast_rows'])==8 and len(q['output_gap_rows'])==16 and len(q['face_invariance_checks'])==8,'All clips and modalities retained')
    r.require(q['actual_binding']==r.snapshot(r.NS+'/actual_outcome_v1.json')['binding'] and q['protocol_binding']==r.snapshot(r.NS+'/protocol_v1.json')['binding'],'Bound actual scored evidence')
    cleanup=a['owned_cleanup'];r.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['job_close']['return_value']==1 and cleanup['failure_facts']==[],'Empty owned Job and checked close')
    baseline=r.load('preservation_v1.json')
    for row in baseline['protected']+p['sources']+list(p['history_inputs'].values())+list(p['corner_inputs'].values()):r.verify(row)
    review=dict(status='PASS_AUTHOR_REAL_MODALITY_HISTORY_AUDIT',author_is_reviewer=True,independent_review=False,blocking_findings=[],binary_prefix_and_corner_checks=checks,raw_expression_invariance_checks=invariant,face_source_consistency_passed=q['face_invariance_all_passed'],physical_Popen_and_Job_close_verified=True,actual_QPC_NFE_verified=True,
        source_snapshot=r.snapshot('assets/audit_e254_modality_history_v1.py'),actual_binding=r.snapshot(r.NS+'/actual_outcome_v1.json')['binding'],quality_binding=r.snapshot(r.NS+'/modality_history_metrics_v1.json')['binding'],protected_files=len(baseline['protected']),protected_raw_and_id5_unchanged=True,model_calls=0,cuda_calls=0,optimizer_updates=0,scientific_acceptance_margin_set=False,full_gradient_scientific_completions='0/2',training_admission='NO_GO')
    print(json.dumps(dict(status=review['status'],binding=r.save('actual_self_review_v1.json',review),expression_invariance_passed=q['face_invariance_all_passed'])))
if __name__=='__main__':main()
