"""CPU readback and fixed whole-support strength description after C32 scoring.

Reads saved motion/metadata only: no parent, labels, optimizer or model calls.
Does not rerun physical scoring or select a source, seed, head or new candidate.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_c010_C32_zero_quality_v1 as q
from assets.audit_c010_ce2_intervention_strength_v1 import arm_coordinates


def finalize(attempt):
    start=time.monotonic()
    import numpy as np
    import psutil
    process=psutil.Process();peak=0
    def check():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        q.require(time.monotonic()-start<90 and peak<=2<<30,'CPU readback90seconds/2GiB')
    root=attempt/'actual_run';p=q.load(attempt/'enabled_protocol_v1.json');q.source_checks(p)
    completion=q.read(root/'completion_v1.json');token=q.read(root/'owner_token_v1.json')
    q.require(completion['status']=='C32_ZERO_UPDATE_QUALITY_EVALUATION_COMPLETE'
              and completion['protocol_sha256']==q.digest(p) and completion['attempt_nonce']==token['nonce']
              and completion['endpoint_update']==32 and completion['actual_model_calls']==25600
              and completion['optimizer_updates']==completion['AD_calls']==0 and completion['resources_closed'] is True,
              'Exact complete C32 zero-update attempt')
    bindings=[q.file_binding(root/'completion_v1.json')]+completion['bindings']
    for b in bindings:q.require(q.file_binding(b['path'])==b,'Final completion binding')
    q.require(not q.Identity(**token['owner']).alive(),'Actual owner must have exited before readback')
    for stage in ('worker','scorer'):
        receipt=q.read(root/(stage+'_owner_receipt_v1.json'))
        q.require(receipt['failure'] is None and receipt['return_code']==0 and not receipt['kernel_job_remaining']
                  and not q.Identity(**receipt['child']).alive(),'Exact owned stage exited')
        bindings.append(q.file_binding(root/(stage+'_owner_receipt_v1.json')))
    life=q.read(root/'lifecycle_v1.json');watch=q.read(root/'watchdog_receipt_v1.json')
    q.require(life['failure'] is None and not life['remaining_job_PIDs'] and life['resources_closed'] is True
              and watch['reason'] is None,'Clean original watchdog/Job lifecycle')
    bindings.append(q.file_binding(root/'watchdog_receipt_v1.json'))
    index=q.read(root/'capture_index_v1.json');q.index_check(p,index,root,token['nonce'])
    bindings += [b for m in index['cases'] for b in (m['component_manifest_binding'],m['arrays_binding'])]
    decision=q.read(root/'quality_decision_v1.json');metrics=q.read(root/'paired_metrics_v1.json')
    q.require(decision['protocol_sha256']==metrics['protocol_sha256']==q.digest(p)
              and decision['attempt_nonce']==metrics['attempt_nonce']==token['nonce']
              and metrics['CPU_label_reads']==len(metrics['cases'])==16
              and completion['quality_decision']==decision['gate_decision'],'One complete score identity')
    # Freeze all accepted motion/input bytes before this new descriptive read.
    frozen=dict(schema='c010_C32_quality_readback_inputs_v1',bindings=bindings,
        reader=q.file_binding(__file__),canonical_layout=q.file_binding(ROOT/'datasets/beat_bvh_layout.py'),
        support='all16 fixed cases',units='normalized192 not physical quality',
        new_model_calls=0,new_updates=0,new_AD=0,new_sampling=0,label_reads=0,parent_checkpoint_reads=0)
    q.bounded_json(attempt/'CPU_readback_inputs_v1.json',frozen)
    arm=arm_coordinates();protected=[i for i in range(192) if i not in arm];responses=[]
    for m in index['cases']:
        check();q.require(m['arrays_binding']['bytes']<=1<<20,'Bound saved capture')
        with np.load(m['arrays_binding']['path'],allow_pickle=False) as z:
            a=z['reference_committed'];b=z['candidate_committed']
        q.require(a.shape==b.shape==(1,60,192) and a.dtype==b.dtype==np.float32
                  and np.isfinite(a).all() and np.isfinite(b).all(),'Whole existing committed F32 outputs')
        q.require(np.array_equal(a[...,protected],b[...,protected]),'Protected168 saved coordinates equal')
        x=a[...,arm].astype(np.float64);delta=b[...,arm].astype(np.float64)-x
        activity=float(np.sqrt(np.mean((x-x.mean(axis=1,keepdims=True))**2)))
        rms=float(np.sqrt(np.mean(delta**2)))
        responses.append(dict(identity=m['identity'],delta_RMS=rms,
            reference_temporal_centered_RMS=activity,
            response_percent=None if activity==0 else 100*rms/activity,
            changed_elements=int(np.count_nonzero(delta)),elements=int(delta.size)))
    ratios=[r['response_percent'] for r in responses if r['response_percent'] is not None]
    changes=[dict(metric=r['metric'],baseline=r['baseline'],candidate=r['candidate'],passed=r['passed'],
                  change_percent=None if r['baseline']==0 else 100*(r['candidate']/r['baseline']-1))
             for r in decision['benefit_checks']]
    bad=decision['regressions'];groups=Counter(r['metric'].split('/')[0] for r in bad)
    for binding in frozen['bindings']+[frozen['reader'],frozen['canonical_layout']]:
        check();q.require(q.file_binding(binding['path'])==binding,'Accepted input unchanged after CPU readback')
    q.source_checks(p)
    q.require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),
              'No Torch/CUDA/model/trainer imports in descriptive readback')
    check()
    result=dict(schema='c010_C32_quality_final_handoff_v1',status='COMPLETE_C32_QUALITY_AND_CPU_READBACK',
        protocol_sha256=q.digest(p),attempt_nonce=token['nonce'],endpoint_update=32,
        actual_generation_fields=25600,new_evaluation_updates=0,new_evaluation_AD_calls=0,
        quality_decision=decision['gate_decision'],core_changes=changes,
        regression_coordinates=len(bad),regression_profiles=dict(groups),
        affected_cases=len({(r['clip'],r['seed']) for r in bad}),
        warning='regression coordinates are related measurements, not independent samples',
        output_strength=dict(responses=responses,
            percent_min_median_max=None if not ratios else [float(f(ratios)) for f in (np.min,np.median,np.max)],
            undefined_zero_reference_activity_cases=16-len(ratios),
            changed_arm_elements=sum(r['changed_elements'] for r in responses),
            arm_elements=sum(r['elements'] for r in responses),
            definition='candidate-reference RMS / temporal-centered E9 arm RMS; normalized units, not quality'),
        all16_protected168_equal=True,old_E9_reference_metrics_exact=decision['old_E9_reference_metrics_exact'],
        resources_closed=True,owner_and_stage_exact_identities_dead=True,watchdog_reason=None,
        evaluation_seconds=completion['owner_seconds'],peak_job_RSS_bytes=life['peak_job_RSS_bytes'],
        CPU_readback_seconds=time.monotonic()-start,CPU_sampled_peak_RSS_bytes=peak,
        new_readback_model_calls=0,new_readback_label_reads=0,new_readback_updates=0,
        default_protocol_still_disabled=q.load()['execution_enabled'] is q.load()['execution_ready'] is False,
        independent_confirmation=False,naturalness='NOT_MEASURED',default_promotion=False,queued_actions=[],
        input_freeze_binding=q.file_binding(attempt/'CPU_readback_inputs_v1.json'))
    q.bounded_json(attempt/'final_handoff_v1.json',result)
    print(json.dumps({k:result[k] for k in ('status','quality_decision','core_changes','regression_coordinates','output_strength','evaluation_seconds')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--attempt',type=Path,required=True)
    finalize(parser.parse_args().attempt.resolve(strict=True))
