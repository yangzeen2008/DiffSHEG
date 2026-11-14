"""Stdlib author audit: exact saved-prefix/diagonal bytes, QPC, real close ledgers."""
from pathlib import Path
import ast,hashlib,importlib.util,json
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e253_runner',ROOT/'assets/probe_e253_cross_history_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def npy(path,shape):
    raw=(ROOT/path).read_bytes();r.require(raw[:8]==b'\x93NUMPY\x01\x00','Original v1 NPY')
    length=int.from_bytes(raw[8:10],'little');header=ast.literal_eval(raw[10:10+length].decode('ascii'))
    r.require(header==dict(descr='<f4',fortran_order=False,shape=shape),'Exact original float32 C-layout')
    payload=raw[10+length:];count=1
    for dim in shape:count*=dim
    r.require(len(payload)==count*4,'Exact byte length');return payload
def main():
    r.framework_free();p=r.load('protocol_v1.json');a=r.load('actual_outcome_v1.json');q=r.load('cross_history_metrics_v1.json');r.check_sources(p)
    r.require(a['status']=='PASS_CROSS_HISTORY_GENERATION' and a['errors']==[] and a['field_calls']==600 and len(a['results'])==4,'Complete exact field count and all cells')
    references={int(s):npy(x['binding']['path'],(4,16,34,192)) for s,x in p['history_inputs'].items()};stride=34*192*4;prefix_bytes=20*192*4;checks=[]
    for case,result in zip(p['cases'],a['results']):
        steps,history=case['steps'],case['history_steps'];label=f'{steps}_{history}'
        r.require(result['steps']==steps and result['history_steps']==history and result['seed']==144130 and result['window_index']==7,'Exact frozen cell order')
        b=result['output_binding'];r.require(r.snapshot(b['path'])['binding']==b,'Bound actual NPY')
        output=npy(b['path'],(4,34,192));prefix=[];whole=[]
        for ci in range(4):
            src=(ci*16+7)*stride;dst=ci*stride
            prefix.append(output[dst:dst+prefix_bytes]==references[history][src:src+prefix_bytes])
            whole.append(output[dst:dst+stride]==references[steps][src:src+stride])
        r.require(all(prefix),'Binary exact saved 20-frame history for every clip')
        if steps==history:r.require(all(whole) and result['diagonal_bitwise_verified'],'Full-window binary exact diagonal replay')
        request=r.load(f'request_{label}.json');start,end=result['start_sample'],result['end_sample'];descriptor=a['owner_descriptor']
        r.require(start['tick']<end['tick']<request['case_deadline_tick']<=descriptor['owner_deadline_tick'],'Original absolute bounded QPC endpoints')
        r.require(end['tick']-start['tick']==result['sampling_ticks'] and result['sampling_ticks']/descriptor['frequency_hz']==result['sampling_seconds'],'Original QPC timing arithmetic')
        r.require(all(start[k]==end[k]==descriptor[k] for k in ('backend','host_id','boot_id','frequency_hz')),'Original clock domain')
        r.require(result['actual_field_calls']==4*steps and result['input_rng_sha256']==p['reference_rng_sha256'],'Real observer and actual CUDA random stream')
        r.require(result['model_hash_before']==result['model_hash_after']==p['encoder_sha256'] and result['optimizer_updates']==0 and not result['parameter_gradients_present'],'Original encoder and no updates')
        close=result['parent_popen_close'];r.require(close['status']=='ORIGINAL_POPEN_PHYSICAL_HANDLE_CLOSED' and close['physical_handle_closed'] and close['primary_failure'] is None and len(close['calls'])==8,'Original physical Popen close')
        r.require(close['original_process']['pid']==result['pid'] and close['original_process']['returncode']==0,'Exact worker exit')
        r.require(close['calls'][3]['return_value']==0 and close['calls'][6]['return_value'] is True and close['calls'][7]['return_value']==0 and close['calls'][7]['last_error']==6,'Original physical handle ledger')
        if steps!=history:r.require(start['tick']>max(x['end_sample']['tick'] for x in a['results'][:2]),'Both diagonal samples before off-diagonal samples')
        checks.append(dict(solver_steps=steps,history_steps=history,prefix_exact_all_four=prefix,full_window_equal_original_solver=whole,actual_field_calls=result['actual_field_calls'],worker_pid=result['pid']))
    cleanup=a['owned_cleanup'];r.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['job_close']['return_value']==1 and cleanup['failure_facts']==[],'Owned Job empty and physically closed')
    r.require(len(q['cell_rows'])==16 and len(q['contrast_rows'])==8 and len(q['channel_rows'])==816 and len(q['joint_rows'])==752 and len(q['output_gap_rows'])==16 and q['diagonal_scores_replayed'],'Full CPU local scores retained')
    r.require(q['actual_binding']==r.snapshot(r.NS+'/actual_outcome_v1.json')['binding'] and q['protocol_binding']==r.snapshot(r.NS+'/protocol_v1.json')['binding'],'Bound scored real run')
    baseline=r.load('preservation_v1.json')
    for row in baseline['protected']+p['sources']+list(p['history_inputs'].values()):r.verify(row)
    review=dict(status='PASS_AUTHOR_REAL_CROSS_HISTORY_EVIDENCE_AUDIT',author_is_reviewer=True,independent_review=False,blocking_findings=[],binary_NPY_checks=checks,physical_Popen_and_Job_close_verified=True,both_diagonals_before_offdiagonals=True,actual_QPC_and_NFE_verified=True,protected_files=len(baseline['protected']),protected_raw_and_id5_unchanged=True,
        source_snapshot=r.snapshot('assets/audit_e253_cross_history_v1.py'),actual_binding=r.snapshot(r.NS+'/actual_outcome_v1.json')['binding'],quality_binding=r.snapshot(r.NS+'/cross_history_metrics_v1.json')['binding'],model_calls=0,cuda_calls=0,optimizer_updates=0,formal_margin='NOT_SET',full_gradient_scientific_completions='0/2',training_admission='NO_GO')
    print(json.dumps(dict(status=review['status'],binding=r.save('actual_self_review_v1.json',review),protected_files=len(baseline['protected']))))
if __name__=='__main__':main()
