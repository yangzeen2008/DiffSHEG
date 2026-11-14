"""One fixed, no-training CPU reference baseline. Default validates a prepared plan only."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import report_c010_automatic_evaluation_v1 as p
RUN=ROOT/'logs/c010_reference_retrieval_baseline_20261024_r3'
SELF=ROOT/'assets/run_c010_reference_retrieval_baseline_v3.py'
WORKER=ROOT/'assets/c010_reference_retrieval_worker_v3.py'


def prepare():
    p.require(not RUN.exists(),'New once-only baseline namespace')
    old=p.read(ROOT/'logs/e580_matched_pilot_bank_and_driver_20261020/paired_pilot_launch_plan_v3.json')
    source=p.read(ROOT/old['selection_binding']['path'])['source_selection']
    fit=[r for r in source if r['role']=='pilot_training'];monitor=[r for r in source if r['role']=='development_monitor']
    p.require(len(fit)==24 and len(monitor)==8 and not ({r['clip'] for r in fit}&{r['clip'] for r in monitor}),'Fixed source-disjoint opened split')
    audit=p.read(p.DEFAULT_AUDIT);rows,bindings,*unused=p.prepare(audit)
    inputs=[p.bind(SELF),p.bind(WORKER),p.bind(ROOT/'assets/report_c010_automatic_evaluation_v1.py'),
        p.bind(ROOT/'assets/c010_known_expression_pair_protocol_v1.py'),p.bind(ROOT/'assets/c010_known_expression_pair_runtime_v2.py'),
        p.bind(ROOT/'assets/c010_self_motion_report_worker_v1.py'),old['selection_binding'],old['platform_binding'],old['environment_binding'],
        old['primitive_topology_binding']]+[b for b in old['source_bindings'] if b['path'].startswith(('utils/rollout_objectives','datasets/rotation_converter','datasets/beat_bvh_layout','assets/e580_paired_recipe_score_worker_v3'))]
    # v3 scoring source is later than the old closure; bind it explicitly.
    inputs.extend([p.bind(ROOT/'assets/e580_paired_recipe_score_worker_v3.py'),p.bind(ROOT/'assets/run_c010_reference_retrieval_baseline_v1.py'),p.bind(ROOT/'assets/c010_reference_retrieval_worker_v1.py')])
    inputs.extend([p.bind(ROOT/'assets/run_c010_reference_retrieval_baseline_v2.py'),p.bind(ROOT/'assets/c010_reference_retrieval_worker_v2.py'),p.bind(ROOT/'assets/check_c010_reference_retrieval_io_v1.py'),p.bind(ROOT/'logs/c010_reference_retrieval_io_tests_20261024/result_v1.json')])
    baseline=[rows['x0',240,seed,i]['_binding'] for seed in (144123,244123) for i in range(8)]
    self_motion=p.bind(ROOT/'logs/c010_automatic_self_motion_report_20261024/physical_self_motion_v1.json')
    for b in inputs+baseline+[self_motion]+list(old['banks'].values()):p.require(p.bind(ROOT/b['path'])==b,'Original bound material unchanged')
    plan=dict(status='FROZEN_CPU_REFERENCE_BASELINE_NOT_MODEL_REPAIR',algorithm='same-speaker cosine nearest mean(first34 HuBERT1024); lowest global index tie; retain one real contiguous60-frame trajectory',
        control='same-speaker library unit-vector centroid medoid, independent of query audio; no learned parameter or query-label fitting',
        new_information='312 real motion segments from24 already-open pilot-training clips; query clips excluded; library is an added deployment requirement',
        query_information='first34 frames of current original HuBERT and speaker only; no later query audio or query GT',
        transform='copy one continuous library segment; no time warp, blend, filter, scale, retarget or relabel',
        training_sources=fit,monitor_sources=monitor,training_bank=old['banks']['training'],generation_bank=old['banks']['monitor_generation'],scoring_bank=old['banks']['monitor_scoring'],
        topology_binding=old['primitive_topology_binding'],platform_binding=old['platform_binding'],environment_binding=old['environment_binding'],
        x0_score_bindings=baseline,self_motion_reference_binding=self_motion,source_bindings=list({b['path']:b for b in inputs}.values()),
        numeric_contract={k:old[k] for k in ('independent_metric_absolute_tolerance','independent_metric_relative_tolerance','numerical_resolution_floor')},
        decision='All8 sources retained. Compare173 coordinates to x0 per-source mean of two existing seeds without fabricating a baseline trajectory. Any increase closes audio-retrieval joint-improvement direction; control contrasts are descriptive. No default promotion even if this reference passes.',
        limits=dict(maximum_attempts=1,owner_seconds=150,generation_timeout_seconds=40,scoring_timeout_seconds=90,worker_RSS_bytes=2<<30,export_bytes=64<<20),
        new_model_calls=0,optimizer_updates=0,automatic_retry=False,automatic_library_expansion=False)
    plan['technical_repair_of']='logs/c010_reference_retrieval_baseline_20261024_r2/actual_outcome_v1.json'
    plan['preserved_partial_capture_binding']=p.bind(ROOT/'logs/c010_reference_retrieval_baseline_20261024_r2/audio_nearest_capture_v1.npz')
    plan['repair_scope']='Fix own exclusive-output reads for hashing, while retaining query GT denial; deterministic recipe/data/budget unchanged. r2 published its first capture but no selection receipt or scoring; rebuilt nearest output must match it exactly before scoring.'
    RUN.mkdir();p.save(RUN/'plan_v1.json',plan)
    print(json.dumps(dict(status=plan['status'],reference_segments=312,query_sources=8,model_calls=0,optimizer_updates=0)))


def execute():
    p.require(not (RUN/'run_consumed_v1.json').exists(),'One bounded CPU attempt, no automatic retry')
    plan=p.read(RUN/'plan_v1.json')
    for b in plan['source_bindings']:p.require(p.bind(ROOT/b['path'])==b,'Prepared source unchanged')
    start=time.monotonic();p.save(RUN/'run_consumed_v1.json',dict(plan_binding=p.bind(RUN/'plan_v1.json'),started_monotonic=start,maximum_attempts=1))
    env=p.read(ROOT/plan['environment_binding']['path']);outcome=dict(status='INCOMPLETE',errors=[])
    try:
        for phase,timeout in [('generate',40),('score',90)]:
            remaining=150-(time.monotonic()-start);p.require(remaining>5,'Reserve within fixed150 seconds')
            result=subprocess.run([sys.executable,'-I','-S','-B','-X','utf8',str(WORKER),'--phase',phase,'--plan',str(RUN/'plan_v1.json')],cwd=ROOT,
                env=dict(os.environ,**env['expected_CPU'],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                capture_output=True,text=True,encoding='utf8',timeout=min(timeout,remaining-2),creationflags=subprocess.CREATE_NO_WINDOW)
            for kind,value in [('stdout',result.stdout),('stderr',result.stderr)]:
                with (RUN/f'{phase}_{kind}.txt').open('x',encoding='utf8') as stream:stream.write(value)
            p.require(result.returncode==0,'CPU '+phase+' failed; preserve attempt')
            if phase=='generate':
                p.require(p.bind(RUN/'audio_nearest_capture_v1.npz')['sha256']==plan['preserved_partial_capture_binding']['sha256'],'Repaired deterministic output must exactly match preserved r2 capture before any scoring')
                p.save(RUN/'selection_binding_v1.json',p.bind(RUN/'selection_receipt_v1.json'))
        outcome['status']=p.read(RUN/'CPU_score_result_v1.json')['status']
    except BaseException as exc:outcome['errors'].append(dict(type=type(exc).__name__,message=str(exc)))
    outcome.update(owner_seconds=time.monotonic()-start,model_calls=0,GPU_calls=0,optimizer_updates=0,automatic_retry=False,default_promotion=False)
    p.save(RUN/'actual_outcome_v1.json',outcome);print(json.dumps(outcome))
    return not outcome['errors']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group()
    group.add_argument('--prepare',action='store_true');group.add_argument('--execute',action='store_true');args=parser.parse_args()
    if args.prepare:prepare()
    elif args.execute:sys.exit(0 if execute() else 1)
    else:
        plan=p.read(RUN/'plan_v1.json')
        for b in plan['source_bindings']:p.require(p.bind(ROOT/b['path'])==b,'Frozen source')
        print(json.dumps(dict(status='CPU_VALIDATE_ONLY',model_calls=0,optimizer_updates=0)))
