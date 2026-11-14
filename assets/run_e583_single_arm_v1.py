"""Default CPU validation; bounded single-zero-input arm with immutable velocity reuse."""
from pathlib import Path
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets.e583_pipeline_contract_v1 import p
SELF='assets/run_e583_single_arm_v1.py'


def validate():
    p.c.framework_free();plan=p.read(p.PLAN)
    for b in plan['source_bindings']+plan['variant_bindings']+[plan['schedule_binding'],plan['protocol_binding'],plan['environment_binding'],plan['platform_binding']]:p.check(b)
    for b in list(plan['banks'].values())+[plan['reference_smoke_binding']]+plan['reference_update_bindings']+plan['reference']['all_32_score_bindings']:p.check(b)
    p.require(len(plan['reference_update_bindings'])==240 and len(plan['reference']['all_32_score_bindings'])==32,'All original draws and reference cases')
    rows=[p.read(b['path']) for b in plan['reference_update_bindings']]
    p.require([r['step'] for r in rows]==list(range(240)) and all(r['recipe']=='velocity' and not r['smoke'] for r in rows),'Original full reference arm')
    p.require(plan['total_owner_seconds']==1200 and plan['expected_forwards']==3443 and plan['hard_forward_cap']==3500,'One bounded new arm')
    for path in ('assets/e583_single_arm_gpu_worker_v1.py','assets/e583_single_arm_score_worker_v1.py'):
        compile((ROOT/path).read_text('utf8'),path,'exec')
    return plan


def guard_worker(folder):
    folder=ROOT/folder;token=p.read(str(folder.relative_to(ROOT))+'/token.json')
    p.require(os.getppid()==token['parent_pid'] and os.environ.get('E583_PILOT_NONCE')==token['nonce'],'Original guard worker')
    p.save(folder,'ready.json',dict(pid=os.getpid()))
    while True:
        try:p.clock(token,folder/'STOP.json')
        except RuntimeError as exc:
            p.save(folder,'stopped.json',dict(reason=str(exc),framework_loaded=False));return
        time.sleep(.01)


def owned(folder,phase,token,plan,guard=None):
    environment=p.read(plan['environment_binding']['path']);qpc,unused,closer,support=p.c.helpers()
    jobs=qpc.load_bound_module(environment['phase_job_factory_source']['binding'])
    job=proc=cleanup=construction=None;errors=[];peak=0;triggered=False;began=time.monotonic()
    def budget():
        nonlocal peak
        p.require(time.monotonic()-began<(4 if guard else 900 if phase=='GPU' else 180),'Actual phase watchdog')
        if not guard:p.clock(token,folder/'STOP.json')
        if job is not None:
            members=job.members();peak=max(peak,sum(v['rss_bytes'] for v in members.values()))
            p.require(len(members)<=1 and peak<(256<<20 if guard else 8<<30),'Owned process count/RSS cap')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        env=dict(os.environ,**environment['expected_GPU' if phase=='GPU' and not guard else 'expected_CPU'],
            E583_PILOT_NONCE=token['nonce'],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        source=SELF if guard else 'assets/e583_single_arm_'+('gpu' if phase=='GPU' else 'score')+'_worker_v1.py'
        args=['--guard-worker',str(folder.relative_to(ROOT))] if guard else []
        with (folder/(phase+'_stdout.txt')).open('xb') as stdout,(folder/(phase+'_stderr.txt')).open('xb') as stderr:
            proc=subprocess.Popen([p.c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/source)]+args,cwd=ROOT,env=env,
                stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:
                budget()
                if guard=='STOP' and not triggered and (folder/'ready.json').exists():
                    p.save(folder,'STOP.json',dict(reason='E583 actual current STOP guard'));triggered=True
                time.sleep(.01 if guard else .1)
        p.require(proc.returncode==0,'Original worker returned zero')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
            lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    closed=bool(cleanup and p.bank_export.closed(cleanup))
    result=dict(errors=errors,owned_cleanup=cleanup,resources_closed=closed,peak_RSS_bytes=peak,seconds=time.monotonic()-began)
    p.save(folder,phase+'_owned_outcome_v1.json',result)
    if not errors and closed:
        from assets.audit_e273_single_real_field_precision_v1 import not_live
        member=cleanup['popen_close']['original_process']
        result['exit_verification']=not_live(dict(pid=member['pid'],native_birth_100ns=member['native_create_time_100ns']))
    return result


def preflight(plan):
    folder=ROOT/p.NS;guards=[]
    for mode in ('STOP','deadline'):
        where=folder/('guard_'+mode);where.mkdir(exist_ok=False)
        now=time.monotonic_ns();token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=now,
            owner_deadline_ns=now+1200*10**9,phase_deadline_ns=now+int(.8*1e9) if mode=='deadline' else now+4*10**9)
        p.save(where,'token.json',token)
        outcome=owned(where,'CPU',token,plan,guard=mode)
        p.require(not outcome['errors'] and outcome['resources_closed'],'Current guard resources closed')
        reason=p.read(str(where.relative_to(ROOT))+'/stopped.json')['reason']
        p.require(('E583_STOP' if mode=='STOP' else 'E583_PHASE_DEADLINE') in reason,'Worker detects current actual stop condition')
        guards.append(dict(mode=mode,outcome=outcome,reason=reason))
    # This is a readback of real reference data, not fabricated zero-arm outputs.
    rows=[p.read(b['path']) for b in plan['reference']['all_32_score_bindings']]
    original=p.read(plan['reference']['original_score_binding']['path'])
    for step in (0,240):
        summary=next(x for x in original['source_equal_weight_summaries'] if (x['recipe'],x['step'])==('velocity',step))
        for key,field in (('pose','pose_RMS_radians'),('face','face_RMSE_coefficients')):
            means=[]
            for source in range(8):
                cases=[r for r in rows if r['source_index']==source and r['step']==step]
                p.require(len(cases)==2,'All nested reference seeds')
                import math
                means.append(math.fsum(r[field] for r in cases)/2)
            p.require(math.fsum(means)/8==summary[key],'Exact original reference aggregation')
    return p.save(folder,'preflight_v1.json',dict(status='PASS_SINGLE_NEW_ARM_PIPELINE_CPU_PREFLIGHT',plan_binding=p.bind(p.PLAN),
        guard_results=guards,original_velocity_cases=32,original_reference_aggregation_exact=True,
        new_GPU_calls=0,new_updates=0,reference_reuse_GPU_equivalence_still_required=True))


def execute(plan):
    pre=p.read(p.NS+'/preflight_v1.json');p.check(pre['plan_binding'])
    p.require(pre['status']=='PASS_SINGLE_NEW_ARM_PIPELINE_CPU_PREFLIGHT','Current CPU preflight')
    memory=ctypes.create_string_buffer(64);ctypes.c_ulong.from_buffer(memory).value=64
    p.require(ctypes.windll.kernel32.GlobalMemoryStatusEx(memory),'Actual host resources')
    host=ctypes.c_ulonglong.from_buffer(memory,16).value
    info=subprocess.run(['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15)
    expected=p.read(plan['environment_binding']['path'])['expected_GPU']['CUDA_VISIBLE_DEVICES']
    matched=[line.split(',') for line in info.stdout.splitlines() if line.split(',')[0].strip()==expected]
    p.require(len(matched)==1,'Original GPU UUID')
    free=int(matched[0][1].strip())*(1<<20)
    if host<10<<30 or free<9<<30:
        print(json.dumps(dict(status='RESOURCE_GATE_NOT_MET_NO_START',host_available_GiB=host/(1<<30),GPU_free_MiB=free//(1<<20))));return
    folder=ROOT/p.RUN;folder.mkdir(exist_ok=False);(folder/'CPU_scores_v1').mkdir()
    began=time.monotonic_ns();token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,
        owner_start_ns=began,owner_deadline_ns=began+1200*10**9,plan_binding=p.bind(p.PLAN))
    p.save(folder,'run_consumed_v1.json',token)
    phases=[];errors=[];status='STOP_INCOMPLETE'
    for phase in ('GPU','CPU'):
        outcome=owned(folder,phase,token,plan);phases.append(dict(phase=phase,**outcome))
        if outcome['errors'] or not outcome['resources_closed']:
            errors.append(dict(phase=phase,errors=outcome['errors']));break
    if not errors:
        p.clock(token,folder/'STOP.json');status=p.read(p.RUN+'/CPU_score_result_v1.json')['status']
    p.save(folder,'actual_outcome_v1.json',dict(status=status,phases=phases,errors=errors,
        owner_seconds=(time.monotonic_ns()-began)/1e9,original_owner_deadline_unchanged=True,
        reference_training_repeated=False,automatic_extension=False,default_promotion=False))
    print(json.dumps(dict(status=status,errors=errors,owner_seconds=(time.monotonic_ns()-began)/1e9),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight',action='store_true');parser.add_argument('--execute-recommended-pilot',action='store_true')
    parser.add_argument('--guard-worker');args=parser.parse_args()
    if args.guard_worker:guard_worker(args.guard_worker)
    else:
        plan=validate()
        if args.preflight:print(json.dumps(preflight(plan),ensure_ascii=False))
        elif args.execute_recommended_pilot:execute(plan)
        else:print(json.dumps(dict(status='CPU_VALIDATION_PASS',new_GPU_calls=0,new_updates=0)))
