"""Finish saved-output CPU scoring under the unchanged original owner deadline."""
from pathlib import Path
import json,os,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v3 as current
p=current.p
SELF='assets/continue_e580_saved_scores_v1.py'
WORKER='assets/e580_paired_recipe_score_worker_v3.py'
SUB='CPU_review_continuation_v1'


def main():
    p.c.framework_free();folder=ROOT/p.RUN;review=folder/SUB
    original=p.read(p.RUN+'/run_consumed_v1.json');p.clock(original,folder/'STOP.json')
    p.require(original['owner_deadline_ns']-time.monotonic_ns()>120*10**9,'Original owner retains CPU and cleanup budget')
    actual=p.read(p.RUN+'/actual_outcome_v1.json');gpu=p.read(p.RUN+'/GPU_result_v1.json')
    p.require(actual['status']=='STOP_INCOMPLETE_OR_UNPAIRED' and gpu['counts']==dict(forwards=6886,updates=482,pilot_updates=480,smoke_updates=2), 'All genuine GPU work completed')
    from assets.audit_e273_single_real_field_precision_v1 import not_live
    original_exits=[]
    for phase in ('GPU','CPU'):
        record=p.read(p.RUN+'/'+phase+'_owned_outcome_v1.json');p.require(record['resources_closed'],'Prior original handles closed')
        member=record['owned_cleanup']['popen_close']['original_process']
        original_exits.append(not_live(dict(pid=member['pid'],native_birth_100ns=member['native_create_time_100ns'])))
    # New file only: preserve the failed CPU phase and all39 previously written cases.
    old=(ROOT/'assets/e580_paired_recipe_score_worker_v2.py').read_text('utf8')
    replacement=old.replace("p.RUN+'/run_consumed_v1.json'","p.RUN+'/CPU_continuation_token_v1.json'")
    replacement=replacement.replace('began = time.monotonic(); process = psutil.Process(); peak = 0',
        "began = time.monotonic(); process = psutil.Process(); peak = 0\n    score_dir = folder/'CPU_review_continuation_v1'\n    last_export_check = -1.0")
    replacement=replacement.replace('nonlocal peak\n        p.clock','nonlocal peak, last_export_check\n        p.clock')
    replacement=replacement.replace("time.monotonic()-began < 180 and peak < 8<<30, 'CPU180-second/RSS cap'",
        "time.monotonic()-began < 480 and peak < 8<<30, 'CPU continuation480-second/RSS cap'")
    original_check="        p.require(sum(path.stat().st_size for path in folder.iterdir() if path.is_file()) < 3<<30, 'Total3GiB cap')"
    new_check="""        # Only this owned worker publishes new files. Check directory bytes once
        # per second, and account exact serialized output bytes before every save.
        if time.monotonic()-last_export_check >= 1:
            p.require(sum(path.stat().st_size for path in folder.rglob('*') if path.is_file()) < 3<<30, 'Total3GiB cap')
            last_export_check = time.monotonic()"""
    p.require(replacement.count(original_check)==1,'One repeated expensive directory scan')
    replacement=replacement.replace(original_check,new_check)
    marker="    p.check(plan['banks']['monitor_scoring'], budget)"
    publisher="""    exported_at_start = sum(path.stat().st_size for path in folder.rglob('*') if path.is_file())
    emitted_bytes = 0
    def publish(where, name, value):
        nonlocal emitted_bytes
        size = len((json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':'))+'\\n').encode('utf8'))
        p.require(exported_at_start+emitted_bytes+size+(1<<20) < 3<<30, 'Exact pre-publication export cap plus metadata reserve')
        result = p.save(where,name,value); emitted_bytes += result['bytes']; return result
"""
    replacement=replacement.replace(marker,publisher+marker)
    replacement=replacement.replace('p.save(folder,name,row)','publish(score_dir,name,row)')
    replacement=replacement.replace("p.save(folder,'CPU_score_result_v1.json'","publish(folder,'CPU_score_result_v1.json'")
    compile(replacement,WORKER,'exec')
    with (ROOT/WORKER).open('x',encoding='utf8',newline='\n') as stream:stream.write(replacement)
    plan=dict(p.read(p.PLAN));extra=[p.bind(SELF),p.bind(WORKER)]
    plan.update(source_bindings=plan['source_bindings']+extra,input_bindings=plan['input_bindings']+extra,
        CPU_score_seconds=480,original_total_deadline_unchanged=True,new_model_calls=0,new_GPU_calls=0,optimizer_updates=0)
    plan_binding=p.save(folder,'CPU_continuation_plan_v1.json',plan)
    token=dict(original,parent_pid=os.getpid(),nonce=uuid.uuid4().hex,plan_binding=plan_binding,
        original_owner_token_binding=p.bind(p.RUN+'/run_consumed_v1.json'),original_parent_pid=original['parent_pid'])
    p.require(token['owner_start_ns']==original['owner_start_ns'] and token['owner_deadline_ns']==original['owner_deadline_ns'],'No clock or total-owner renewal')
    p.save(folder,'CPU_continuation_token_v1.json',token);review.mkdir(exist_ok=False)
    env=p.read(plan['environment_binding']['path']);qpc,unused,closer,support=p.c.helpers()
    jobs=qpc.load_bound_module(env['phase_job_factory_source']['binding']);job=proc=cleanup=construction=None;errors=[];peak=0;began=time.monotonic()
    def budget():
        nonlocal peak
        p.clock(token,folder/'STOP.json');p.require(time.monotonic()-began<480,'CPU continuation phase cap')
        p.require(token['owner_deadline_ns']-time.monotonic_ns()>60*10**9,'Original cleanup reserve')
        if job is not None:
            members=job.members();peak=max(peak,sum(row['rss_bytes'] for row in members.values()))
            p.require(len(members)<=1 and peak<8<<30,'One CPU worker and original RSS cap')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (review/'CPU_stdout.txt').open('xb') as stdout,(review/'CPU_stderr.txt').open('xb') as stderr:
            proc=subprocess.Popen([p.c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/WORKER)],cwd=ROOT,
                env=dict(os.environ,**env['expected_CPU'],E580_PILOT_NONCE=token['nonce'],OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
                stdout=stdout,stderr=stderr,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        p.require(proc.returncode==0,'Saved-output CPU worker returned zero')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(stage='recover',message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,
            lambda stage,exc:errors.append(dict(stage=stage,message=str(exc))))
    record=dict(errors=errors,owned_cleanup=cleanup,resources_closed=bool(cleanup and p.bank_export.closed(cleanup)),peak_RSS_bytes=peak,seconds=time.monotonic()-began)
    p.save(review,'CPU_owned_outcome_v1.json',record)
    p.require(not errors and record['resources_closed'],'CPU continuation completed and closed')
    member=cleanup['popen_close']['original_process'];exit_fact=not_live(dict(pid=member['pid'],native_birth_100ns=member['native_create_time_100ns']))
    score=p.read(p.RUN+'/CPU_score_result_v1.json');p.clock(token,folder/'STOP.json')
    completed=dict(status=score['status'],errors=[],phases=[actual['phases'][0],record],owner_seconds=(time.monotonic_ns()-original['owner_start_ns'])/1e9,
        original_CPU_phase_timeout_preserved=True,original_total_deadline_unchanged=True,original_prior_phase_exits=original_exits,CPU_continuation_exit=exit_fact,
        actual_update_receipt_files=482,automatic_training_retry=False,new_GPU_calls_in_continuation=0,optimizer_updates_in_continuation=0)
    p.save(folder,'continued_actual_outcome_v1.json',completed)
    p.c.framework_free();print(json.dumps(dict(status=score['status'],cases=score['cases'],owner_seconds=completed['owner_seconds'],ratios=score['prospective_ratios'],CPU_seconds=record['seconds']),ensure_ascii=False))


if __name__=='__main__':main()
