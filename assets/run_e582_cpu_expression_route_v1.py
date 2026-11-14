"""One bounded owned CPU check of the independent expression-route control."""
from pathlib import Path
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v3 as old
p=old.p
NS='logs/e582_expression_route_CPU_20261021'
SELF='assets/run_e582_cpu_expression_route_v1.py'
WORKER='assets/e582_expression_route_cpu_worker_v1.py'


def main(execute):
    p.c.framework_free()
    from assets.e582_expression_input_ablation_v1 import method_unit
    compile(method_unit(),'E582_declared_single_input_intervention','exec')
    source_paths=[SELF,WORKER,'assets/e582_expression_input_ablation_v1.py','models/transformer.py',
                  'utils/prefix_conditioning.py','assets/e580_paired_recipe_methods_v1.py']
    for name in source_paths:compile((ROOT/name).read_text('utf8'),name,'exec')
    if not execute:
        print(json.dumps(dict(status='CPU_SOURCE_VALIDATION_PASS',GPU_calls=0,updates=0)));return
    memory=ctypes.create_string_buffer(64);ctypes.c_ulong.from_buffer(memory).value=64
    p.require(ctypes.windll.kernel32.GlobalMemoryStatusEx(memory),'Actual available physical memory')
    available=ctypes.c_ulonglong.from_buffer(memory,16).value
    p.require(available>=6<<30,'CPU check requires6GiB free host memory')
    prior=p.read(p.PLAN);folder=ROOT/NS;folder.mkdir(exist_ok=False)
    environment=p.read(prior['environment_binding']['path'])
    plan=dict(status='FROZEN_CPU_ONLY_REAL_MODEL_WIRING_CHECK',source_bindings=[p.bind(x) for x in source_paths],
              configuration_binding=prior['variant_bindings'][1],training_bank_binding=prior['banks']['training'],
              environment_binding=prior['environment_binding'],platform_binding=prior['platform_binding'],
              maximum_forwards=15,maximum_RSS_bytes=4<<30,CPU_work_seconds=240,total_owner_seconds=270,
              available_host_bytes_at_launch=available,optimizer_updates=0,GPU_calls=0,quality_evaluated=False)
    p.save(folder,'CPU_plan_v1.json',plan)
    began=time.monotonic_ns()
    token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=began,
               work_deadline_ns=began+240*10**9,owner_deadline_ns=began+270*10**9)
    p.save(folder,'CPU_owner_v1.json',token)
    qpc,unused,closer,support=p.c.helpers()
    jobs=qpc.load_bound_module(environment['phase_job_factory_source']['binding'])
    job=proc=cleanup=construction=None;errors=[];peak=0
    def budget():
        nonlocal peak
        p.require(time.monotonic_ns()<token['work_deadline_ns'] and not (folder/'STOP.json').exists(),'E582 CPU deadline/STOP')
        if job is not None:
            members=job.members();peak=max(peak,sum(row['rss_bytes'] for row in members.values()))
            p.require(len(members)<=1 and peak<4<<30,'One owned CPU worker,4GiB RSS cap')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (folder/'CPU_stdout.txt').open('xb') as stdout,(folder/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([p.c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/WORKER)],cwd=ROOT,
                env=dict(os.environ,**environment['expected_CPU'],E582_CPU_NONCE=token['nonce'],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                stdout=stdout,stderr=stderr,creationflags=4)
            job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        p.require(proc.returncode==0,'Real CPU worker returned zero')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
            lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    closed=bool(cleanup and p.bank_export.closed(cleanup))
    record=dict(status='PASS' if not errors and closed else 'STOP',errors=errors,owned_cleanup=cleanup,
                resources_closed=closed,peak_RSS_bytes=peak,owner_seconds=(time.monotonic_ns()-began)/1e9,
                optimizer_updates=0,GPU_calls=0,automatic_retry=False)
    p.save(folder,'CPU_owned_outcome_v1.json',record)
    p.require(not errors and closed,'CPU implementation check and cleanup complete')
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    member=cleanup['popen_close']['original_process']
    exit_fact=not_live(dict(pid=member['pid'],native_birth_100ns=member['native_create_time_100ns']))
    result=p.read(NS+'/CPU_result_v1.json')
    p.require(result['real_network_forwards']==15 and not result['quality_evaluated'] and not result['matched_training_ready'],'Implementation scope only')
    p.save(folder,'completed_CPU_handoff_v1.json',dict(status=result['status'],result_binding=p.bind(NS+'/CPU_result_v1.json'),
        owned_outcome_binding=p.bind(NS+'/CPU_owned_outcome_v1.json'),original_worker_exit=exit_fact,
        owner_seconds=record['owner_seconds'],resources_closed=True,implementation_ready=True,matched_training_ready=False,
        new_GPU_calls=0,new_training_updates=0,next_task='Define a single matched velocity-enabled versus zero-expression-input pilot; no existing pilot is reopened.'))
    print(json.dumps(dict(status=result['status'],forwards=15,parameters=result['parameters'],owner_seconds=record['owner_seconds'],resources_closed=True),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute-cpu-check',action='store_true')
    main(parser.parse_args().execute_cpu_check)
