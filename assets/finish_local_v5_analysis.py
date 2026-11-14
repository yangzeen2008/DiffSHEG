"""Bounded collector for the already-running validation, without restarting inference.

The initial coordinator loaded an overly strict raw-Euler GT equality check.
Only that known analysis-only failure is eligible for the physical-SO(3) check;
all inference failures remain blocked. Original failure receipt is preserved.
"""
import json
import time
import torch
import validate_local_v5_pilot as v


def main():
    torch.set_num_threads(4)
    status=v.OUT/'analysis_collector_status.json'
    if status.exists():raise FileExistsError(status)
    def emit(stage,**extra):
        status.write_text(json.dumps({'stage':stage,'time':time.strftime('%Y-%m-%dT%H:%M:%S'),**extra},indent=2),encoding='utf-8')
    emit('WAITING_FOR_EXISTING_INFERENCE',timeout_seconds=2400)
    deadline=time.monotonic()+2400
    try:
        while not (v.OUT/'failed.json').exists() and not (v.OUT/'complete.json').exists():
            if time.monotonic()>deadline:raise TimeoutError('Inference left untouched; collector wait expired')
            time.sleep(10)
        if (v.OUT/'complete.json').exists():
            emit('ALREADY_COMPLETE');return
        failure=json.loads((v.OUT/'failed.json').read_text())
        # The original assertion carries exactly the failing modality string.
        if failure.get('error')!='gesture':raise RuntimeError('Unexpected original failure: '+str(failure))
        jobs=json.loads((v.OUT/'jobs.json').read_text())
        if len(jobs)!=3 or (v.OUT/'comparison_contract.json').exists():
            raise RuntimeError('Inference ledger incomplete or metrics already exist')
        audit=json.loads((v.OUT/'checkpoint_audit.json').read_text())
        if audit['training_code_sha256']!=v.pilot.code_fingerprint():raise RuntimeError('Training code changed')
        reference=next(r for r in audit['files'] if r['name']=='ckpt_e004.tar')
        checkpoint=v.ROOT/'checkpoints/beat'/v.pilot.PILOT/'model/ckpt_e004.tar'
        if v.pilot.file_hash(checkpoint)!=reference['sha256']:raise RuntimeError('Checkpoint changed')
        for job in jobs:
            for kind,suffix in (('gesture','*.npy'),('expression','*.npy'),('audio','*.wav')):
                if len(list((v.Path(job['root'])/kind).glob(suffix)))!=100:raise RuntimeError('Incomplete outputs')
        emit('ANALYZING_PHYSICAL_ROTATIONS',inference_restarted=False)
        v.analyze(jobs)
        v.save('complete.json',{'status':'METRICS_COMPLETE_NOT_QUALITY_APPROVAL',
            'time':time.strftime('%Y-%m-%dT%H:%M:%S'),'superseded_analysis_failure':'raw-Euler equality; physical tolerance matches historical v4'})
        emit('METRICS_COMPLETE_NOT_QUALITY_APPROVAL')
    except Exception as error:
        emit('STOPPED_NEEDS_INSPECTION',error=str(error));raise


if __name__=='__main__':main()
