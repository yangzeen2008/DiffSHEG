"""Future authorized full CPU reference stage; never used by CPU preparation."""
from pathlib import Path
import json,math,os,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
SOURCE='assets/reference_e428_before_jvp_v1.py'

def main():
    from assets import probe_e428_direction_v1 as p
    from assets.reference_first_direction_e428_v1 import stream_reference,native_reference
    p.common.framework_free();protocol=p.load('protocol_v1.json');plan=p.load('CPU_reference_plan_v1.json');pipeline=p.load('pipeline_deadline_v1.json');d=pipeline['descriptor'];auth=p.load('user_authorization_v1.json')
    qpc,*unused=p.helpers();clock=qpc.clock_module().NativeQPC();began=time.monotonic();start=clock.sample();p.require(os.getppid()==d['owner_pid'] and auth['scope']==p.SCOPE and auth['direct_human_reply_confirmed'] and auth['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'],'Explicit current case and original reference-stage owner')
    deadline=min(start['tick']+1300*start['frequency_hz'],d['owner_start_tick']+1300*d['frequency_hz'])
    p.require(not any((p.OUT/x).exists() for x in ('stable_parameter_reference_v1.json','direction_capture_v1.json','run_consumed_v1.json','request_v1.json')),'Reference before any new direction/GPU/output')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np,psutil
    np.seterr(over='raise',invalid='raise',divide='raise',under='ignore');process=psutil.Process();peak=0;last_progress=0.
    def budget():
        nonlocal peak
        peak=max(peak,process.memory_info().rss);p.require(qpc.require_domain(d,clock.sample())<deadline and peak<2<<30 and not (p.OUT/'STOP.json').exists(),'Original CPU1300/2GiB/STOP')
        p.require(not any(n.split('.')[0] in ('torch','models','datasets','trainers','scipy') for n in sys.modules),'CPU reference no model/GPU/solver')
        p.require(p.export_bytes()+(1<<20)<32<<20,'Metadata output cap')
    for row in protocol['sources']+protocol['protected']:p.verify(row,budget)
    p.require(plan['protocol_binding']==p.snapshot(p.NS+'/protocol_v1.json')['binding'] and plan['source_binding']==p.snapshot(SOURCE)['binding'],'Frozen reference source and plan')
    with (p.OUT/'stable_reference_progress_v1.jsonl').open('xb') as trace:
        def progress(coords):
            nonlocal last_progress
            now=time.monotonic()
            if now-last_progress>=10:
                trace.write((json.dumps(dict(status='PARTIAL_UNADMITTED_NO_FULL_SHA',coordinates=coords,total_coordinates=156042224,bytes_read=coords*23*8,seconds=now-began))+'\n').encode());trace.flush();os.fsync(trace.fileno());last_progress=now
        result=stream_reference(np,plan['parameter_maps'],plan['named_layout'],protocol['direction_raw_norm'],budget,p.require,p.common.identity,p.common.plain,progress=progress)
    sample=p.save('reference_exact_samples_v1.json',dict(checks=result.pop('exact_samples'),no_synthetic_inputs=True))
    spec=p.read(plan['normal_spec_binding']['path']);native=native_reference(spec,result['products'][:20],result['arithmetic_allowances'][:20]);budget()
    p.require(abs(result['products'][23]-1)<=1e-10 and abs(result['products'][22]+protocol['direction_raw_norm'])<=1e-12+1e-10*protocol['direction_raw_norm'],'Actual rounded unit direction/self product at original limits')
    p.require(not (p.OUT/'direction_capture_v1.json').exists(),'Parameter reference frozen before output observation')
    b=p.save('stable_parameter_reference_v1.json',dict(status='PASS_E428_FULL_PARAMETER_REFERENCE_FROZEN_BEFORE_JVP',protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],source_binding=p.snapshot(SOURCE)['binding'],raw20=result['products'][:20],native28=native,old_composite_adjoint=result['products'][20],middle_composite_adjoint=result['products'][21],new_composite_adjoint=result['products'][22],direction_squared_norm=result['products'][23],rounded_direction_named_digest=result['rounded_direction_named_digest'],source_gradient_binding=protocol['signed_gradient_binding'],positive_raw_normalizer=protocol['direction_raw_norm'],full23_file_bindings=[r['binding'] for r in plan['parameter_maps']],all23_full_SHA_and_named_verified=result['all23_full_SHA_and_named_verified'],complete_coordinates=result['coordinates'],fully_read_bytes=result['bytes_read'],all_input_handles_closed=result['all_handles_closed'],arithmetic_allowances=result['arithmetic_allowances'],sample_binding=sample,CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,raw_JVP_not_observed=True,freeze_sample=clock.sample(),new_GPU_calls=0,new_parameter_VJPs=0,no_direction_file_or_point=True))
    print(json.dumps(dict(status='PASS_E428_REFERENCE_FIRST',binding=b)),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--run']:main()
    else:raise SystemExit('Only inside the separately authorized owned pipeline')
