# -*- coding: utf-8 -*-
"""One explicitly authorized1800sec zero-update case, no phase deadline reset."""
from pathlib import Path
import ast,json,os,subprocess,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e305_restoration_physical_v1 as p
from assets import probe_e305_restored_finite_v1 as finite
SOURCE='assets/run_e305_authorized_case_v1.py'
def main(mode):
    if mode=='prepare':
        p.require(not (p.OUT/'run_consumed_v1.json').exists(),'Single case not consumed')
        prepared=json.loads((ROOT/'logs/e305_thirty_minute_preparation_20261015/whole_case_preparation_review_v1.json').read_bytes())
        for b in prepared['source_bindings']:p.require(p.snapshot(b['path'])['binding']==b,'New guarded sources fixed')
        paths=[SOURCE,'assets/audit_e305_restoration_physical_r2.py','assets/propose_e305_restoration_v1.py','assets/probe_e305_restored_finite_v1.py','assets/audit_e305_restored_prepared_v1.py','assets/audit_e305_restored_finite_v1.py']
        p.save('execution_session_plan_v1.json',dict(status='FROZEN_ONE_AUTHORIZED_CASE_SHARED_QPC_1800',source_bindings=[p.snapshot(x)['binding'] for x in paths],
            protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],CPU_review_plan_binding=p.snapshot(p.NS+'/CPU_review_plan_v1.json')['binding'],
            proposal_plan_binding=p.snapshot('logs/e305_restoration_proposal_20261015/offline_plan_v1.json')['binding'],
            scope='ONE_ZERO_UPDATE_SIX_MERITS_PLUS_ONE_CORRECTED_POINT_TOTAL_1800_SECONDS',
            maximum_calls_per_field=8000,parameter_VJPs=6,optimizer_updates=0,maximum_restoration_iterations=1,
            total_execution_includes='actual collector, CPU map review, CPU solver, finite prepare/review, exactly one actual corrected point and final CPU quality',
            finite_remaining_seconds_required=240,automatic_retries=0))
        print('PREPARED_AUTHORIZED_CASE_COORDINATOR_NO_GPU');return 0
    p.common.framework_free();plan=p.load('execution_session_plan_v1.json');authorization=p.load('user_authorization_v1.json')
    p.require(authorization['direct_human_reply_confirmed'] and authorization['scope']==plan['scope'] and authorization['protocol_binding']==plan['protocol_binding'],'Exact directly approved scope')
    p.require(p.snapshot(p.NS+'/protocol_v1.json')['binding']==plan['protocol_binding'],'Exact approved collector protocol')
    p.require(not (p.OUT/'coordinator_consumed_v1.json').exists(),'One whole case only')
    for b in plan['source_bindings']:p.require(p.snapshot(b['path'])['binding']==b,'Immutable stage actor sources')
    p.save('coordinator_consumed_v1.json',dict(pid=os.getpid(),authorization_binding=p.snapshot(p.NS+'/user_authorization_v1.json')['binding'],automatic_retries=0))
    stages=[];case_status='CASE_NOT_COMPLETED';errors=[];pipeline=None
    try:
        p.require(p.run()==0,'Actual six-map collector completed within original stage bounds')
        pipeline=p.load('pipeline_deadline_v1.json');qpc,jobs,closer,support=p.helpers();clock=qpc.clock_module().NativeQPC()
        def remaining():
            tick=qpc.require_domain(pipeline['descriptor'],clock.sample());p.require(tick<pipeline['descriptor']['owner_deadline_tick'],'Original whole case30min deadline')
            return (pipeline['descriptor']['owner_deadline_tick']-tick)/pipeline['descriptor']['frequency_hz']
        def run_cpu(label,source,args,cap):
            start=clock.sample();job=None;active=None;construction=None;cleanup=None;failure=None;closed=None;peak=0
            def check():
                nonlocal peak
                remaining();now=clock.sample();p.require(now['tick']<start['tick']+cap*now['frequency_hz'],'CPU substage cap and original shared deadline')
                if job is not None:
                    members=job.members();p.require(len(members)<=3,'Owned CPU stage process count');peak=max(peak,sum(m['rss_bytes'] for m in members.values()));p.require(peak<2<<30,'CPU owned stage2GiB RSS')
            try:
                try:job=jobs.create_owned_job(check=check)
                except BaseException as e:construction=e;raise
                command=[p.BASE,'-I','-S','-B','-X','utf8',str(ROOT/source)]+args
                with (p.OUT/(label+'_stdout.txt')).open('xb') as stdout,(p.OUT/(label+'_stderr.txt')).open('xb') as stderr:
                    active=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(active)
                    while active.poll() is None:check();time.sleep(.1)
                    p.require(active.returncode==0,'Actual CPU stage completion: '+label);support.wait_original_process_signal(active,time.monotonic()+2)
                    closed=closer.close_original_popen_handle(active);active=None;p.require(closed['physical_handle_closed'] and closed['primary_failure'] is None,'CPU physical Popen close')
                check()
            except BaseException as e:failure=dict(type=type(e).__name__,message=str(e));raise
            finally:
                if construction is not None:
                    try:job=jobs.recover_failed_job(construction)
                    except BaseException as e:errors.append(dict(stage=label,type=type(e).__name__,message=str(e)))
                if job is not None:cleanup=support.cleanup_original(active,job,closer.close_original_popen_handle,lambda stage,e:errors.append(dict(stage=label+'/'+stage,type=type(e).__name__,message=str(e))))
                row=dict(stage=label,source_binding=p.snapshot(source)['binding'],elapsed_seconds=(clock.sample()['tick']-start['tick'])/start['frequency_hz'],peak_owned_RSS_bytes=peak,failure=failure,cleanup=cleanup,parent_popen_close=closed)
                stages.append(row);p.save('coordinator_stage_'+str(len(stages))+'.json',row)
                p.require(cleanup and cleanup['job_empty'] and cleanup['job_close']['closed'] and not cleanup['failure_facts'],'CPU stage native Job cleanup')
            print(json.dumps(dict(stage=label,status='COMPLETE',remaining_case_seconds=remaining())),flush=True)
        run_cpu('parameter_CPU_review','assets/audit_e305_restoration_physical_r2.py',['run'],240)
        run_cpu('unique_CPU_restoration','assets/propose_e305_restoration_v1.py',['run'],240)
        proposal=json.loads((ROOT/'logs/e305_restoration_proposal_20261015/proposal_review_v1.json').read_bytes())
        if proposal['status']!='ONE_ALL42_MERIT_RESTORATION_AND_BACKWARD_DESCENT_ONLY':
            case_status='PROPOSAL_STOP_NO_FINITE_POINT';return 0
        remaining();finite.prepare();remaining()
        run_cpu('finite_CPU_prepared','assets/audit_e305_restored_prepared_v1.py',[],120)
        p.require(remaining()>=240,'At least240sec in original total case before exactly one finite point')
        p.require(finite.run()==0,'One actual finite point completed within original total deadline');remaining()
        run_cpu('finite_CPU_quality','assets/audit_e305_restored_finite_v1.py',[],240)
        quality=finite.load('author_review_v1.json');remaining();case_status=quality['status']
        return 0
    except BaseException as e:errors.append(dict(type=type(e).__name__,message=str(e)));case_status='AUTHORIZED_CASE_STOP';return 1
    finally:
        if pipeline is None and (p.OUT/'pipeline_deadline_v1.json').exists():pipeline=p.load('pipeline_deadline_v1.json')
        duration=None
        if pipeline is not None:
            qpc,unused,unused,unused=p.helpers();now=qpc.clock_module().NativeQPC().sample();tick=qpc.require_domain(pipeline['descriptor'],now);duration=(tick-pipeline['descriptor']['owner_start_tick'])/now['frequency_hz']
        p.save('authorized_case_outcome_v1.json',dict(status=case_status,errors=errors,CPU_stages=stages,shared_pipeline=pipeline,total_execution_seconds=duration,
            owner_seconds=1800,optimizer_updates=0,training_admitted=False,maximum_corrections=1,automatic_retries=0))
        print(json.dumps(dict(status=case_status,errors=errors,total_execution_seconds=duration)),flush=True)
if __name__=='__main__':sys.exit(main(sys.argv[1]))
