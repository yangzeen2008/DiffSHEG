"""Stdlib exact-byte and original resource audit of real branch replay profiles."""
from pathlib import Path
import ast,importlib.util,json
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e255_runner',ROOT/'assets/probe_e255_branch_prototype_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def npy(path,shape):
    raw=(ROOT/path).read_bytes();assert raw[:8]==b'\x93NUMPY\x01\x00';n=int.from_bytes(raw[8:10],'little');header=ast.literal_eval(raw[10:10+n].decode('ascii'));assert header==dict(descr='<f4',fortran_order=False,shape=shape)
    payload=raw[10+n:];size=4
    for dim in shape:size*=dim
    assert len(payload)==size;return payload
def main():
    r.framework_free();p=r.load('protocol_v1.json');r.check_sources(p);checks=[]
    for mode in ('cpu','gpu'):
        a=r.load(f'actual_{mode}_v1.json');profile=p['profiles'][mode];assert a['status']=='PASS_BRANCH_PROTOTYPE_'+mode.upper() and a['errors']==[] and len(a['results'])==1
        result=a['results'][0];assert result['actual_counts']==profile['expected_counts'] and result['model_hash_before']==result['model_hash_after']==p['encoder_sha256'] and result['optimizer_updates']==0 and not result['parameter_gradients_present'] and result['mode_flags_restored']
        assert result['full_all50_equivalence']==(mode=='gpu') and result['CUDA_context_initialized']==(mode=='gpu')
        shape=(profile['batch_size'],34,192);arrays={}
        for name,b in result['bindings'].items():assert r.snapshot(b['path'])['binding']==b;arrays[name]=npy(b['path'],shape)
        assert arrays['reference']==arrays['equal'];frame_bytes=192*4;pose_bytes=141*4
        ref_face=b''.join(arrays['reference'][i+pose_bytes:i+frame_bytes] for i in range(0,len(arrays['reference']),frame_bytes));candidate_face=b''.join(arrays['candidate'][i+pose_bytes:i+frame_bytes] for i in range(0,len(arrays['candidate']),frame_bytes));assert ref_face==candidate_face
        if mode=='gpu':
            old=npy(p['history_inputs']['50']['binding']['path'],(4,16,34,192));stride=34*frame_bytes
            for ci in range(4):assert arrays['reference'][ci*stride:(ci+1)*stride]==old[(ci*16+7)*stride:(ci*16+8)*stride]
        start,end=result['start_sample'],result['end_sample'];descriptor=a['owner_descriptor'];request=r.load(f'request_{mode}.json')
        assert start['tick']<end['tick']<request['case_deadline_tick']<=descriptor['owner_deadline_tick'] and end['tick']-start['tick']==result['execution_ticks']
        assert result['execution_ticks']/descriptor['frequency_hz']==result['execution_seconds'] and all(start[k]==end[k]==descriptor[k] for k in ('backend','host_id','boot_id','frequency_hz'))
        close=result['parent_popen_close'];assert close['physical_handle_closed'] and close['primary_failure'] is None and len(close['calls'])==8 and close['original_process']['pid']==result['pid'] and close['original_process']['returncode']==0
        assert close['calls'][3]['return_value']==0 and close['calls'][6]['return_value'] is True and close['calls'][7]['return_value']==0 and close['calls'][7]['last_error']==6
        cleanup=a['owned_cleanup'];assert cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['job_close']['return_value']==1 and cleanup['failure_facts']==[]
        assert a['outer_elapsed_seconds']<profile['owner_seconds'] and a['peak_tree_rss_bytes']<p['host_rss_bytes']
        checks.append(dict(mode=mode,shape=list(shape),actual_counts=result['actual_counts'],exact_reference_equal=True,exact_reference_candidate_face=True,full_all50_equivalence=mode=='gpu',worker_pid=result['pid'],resource_close_verified=True))
    cpu=r.load('actual_cpu_v1.json');gpu=r.load('actual_gpu_v1.json');assert cpu['results'][0]['end_sample']['tick']<gpu['results'][0]['start_sample']['tick']
    q=r.load('prototype_quality_v1.json');assert len(q['case_rows'])==8 and q['original_expression_bitwise_preserved'] and not q['full_chain_quality_evaluated'] and not q['standalone_candidate_wall_cost_measured']
    assert q['gpu_actual_binding']==r.snapshot(r.NS+'/actual_gpu_v1.json')['binding'] and q['cpu_actual_binding']==r.snapshot(r.NS+'/actual_cpu_v1.json')['binding']
    baseline=r.load('preservation_v1.json')
    for row in baseline['protected']+p['sources']+list(p['history_inputs'].values()):r.verify(row)
    report=dict(status='PASS_AUTHOR_REAL_BRANCH_PROTOTYPE_AUDIT',author_is_reviewer=True,independent_review=False,blocking_findings=[],profile_checks=checks,CPU_before_GPU_verified=True,
        source_snapshot=r.snapshot('assets/audit_e255_branch_prototype_v1.py'),cpu_actual_binding=r.snapshot(r.NS+'/actual_cpu_v1.json')['binding'],gpu_actual_binding=r.snapshot(r.NS+'/actual_gpu_v1.json')['binding'],quality_binding=r.snapshot(r.NS+'/prototype_quality_v1.json')['binding'],
        protected_files=len(baseline['protected']),protected_raw_and_id5_unchanged=True,model_calls=0,cuda_calls=0,optimizer_updates=0,full_chain_quality_evaluated=False,standalone_wall_cost_measured=False,formal_margin='NOT_SET',training_admission='NO_GO')
    print(json.dumps(dict(status=report['status'],binding=r.save('actual_self_review_v1.json',report),protected_files=len(baseline['protected']))))
if __name__=='__main__':main()
