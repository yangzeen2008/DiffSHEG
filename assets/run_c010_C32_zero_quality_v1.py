"""One independently identified C32 zero-update generation/quality evaluation.

Reuses the frozen generic zero-update capture component and physical score math.
No optimizer, backward, training join, C/E runtime impersonation or retry exists.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import (bounded_json,file_binding,make_token,python_command,
    WindowsJob,await_release,supervise_stage,watchdog,Identity,output_sizes,require)
from utils.c010_ce_live_outputs import LiveResourceGuard

BASE=ROOT/'logs/c010_C32_resource_ready_20261025T043205Z'
CE=ROOT/'logs/c010_ce2_fixed_single_attempt_20261024T212119Z'
DEFAULT=ROOT/'logs/c010_C32_zero_quality_20261025/disabled_protocol_v1.json'
SCHEMA='c010_C32_zero_quality_protocol_v1'
LIMITS=dict(owner_seconds=1800,worker_seconds=1680,watchdog_seconds=1740,CPU_scoring_seconds=120,
    worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
    minimum_available_host_bytes=12<<30,minimum_free_GPU_bytes=9<<30,
    minimum_free_output_disk_bytes=1<<30,output_bytes=64<<20,log_bytes=16<<20)


def read(path):
    path=Path(path);require(path.stat().st_size<=8<<20,'Bounded evaluation metadata')
    return json.loads(path.read_text(encoding='utf-8'))


def digest(p):return hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')).hexdigest()


def prepare():
    from utils.c010_arm_screen_metrics import FROZEN_MATH
    ce=read(CE/'enabled_protocol_v1.json');w=read(BASE/'actual_run/worker_result_v1.json');c=read(BASE/'actual_run/completion_v1.json')
    require(c['actual_updates']==w['updates']==32 and c['resources_closed'] is True,'Completed C32 source')
    head=w['snapshots'][32];require(head['step']==32,'Fixed C32 head')
    cases=[]
    for i,row in enumerate(ce['data']['development']):
        for seed in row['noise_seeds']:
            cases.append(dict(index=len(cases),source_index=i,identity={**{k:row[k] for k in ('clip','source_speaker_id','window_indices')},'seed':seed}))
    require(len(cases)==16,'Fixed eight-source two-seed support')
    paths=['utils/c010_arm_zero_update_pipeline.py','utils/c010_arm_screen_metrics.py',
        'utils/c010_es_control_evaluation.py','utils/c010_arm_screen_gate.py',
        'utils/c010_es_bound_inputs.py','utils/c010_es_owned_process.py','utils/c010_ce_live_outputs.py']+list(FROZEN_MATH)
    inventory={b['path']:b for b in ce['source_bindings']}
    inventory.update({str((ROOT/path).resolve()):file_binding(ROOT/path) for path in paths})
    inventory[str(Path(__file__).resolve())]=file_binding(__file__)
    p=dict(schema=SCHEMA,status='C32_ZERO_UPDATE_EVALUATION_IMPLEMENTED_DISABLED',protocol_file=str(DEFAULT),
        execution_enabled=False,execution_ready=False,endpoint_update=32,field_cap=25600,optimizer_updates=0,AD_calls=0,
        cases=cases,data=dict(development=ce['data']['development']),parent=ce['parent'],limits=LIMITS,
        head_binding=head['binding'],head_sha256=head['head_sha256'],
        CE_lineage_binding=file_binding(CE/'enabled_protocol_v1.json'),C32_worker_binding=file_binding(BASE/'actual_run/worker_result_v1.json'),
        C32_completion_binding=file_binding(BASE/'actual_run/completion_v1.json'),
        prior_metrics_binding=file_binding(CE/'actual_run/production_metrics_v1.json'),
        parent_loader_source_bindings=ce['source_bindings'],source_bindings=list(inventory.values()),
        quality_rule='unchanged per-coordinate nonregression and all5 original >=5percent core benefits versus E9',
        no_label_payloads_in_generation=True,reference_parity_required_against_old_E9_metrics=True,
        no_development_selection=True,independent_confirmation=False,naturalness='NOT_MEASURED',
        default_promotion=False,automatic_retry=False,automatic_extension=False,queued_actions=[])
    DEFAULT.parent.mkdir(exist_ok=False);bounded_json(DEFAULT,p);source_checks(load())
    print(json.dumps(dict(status=p['status'],cases=16,model_calls_planned=25600,updates=0)))


def load(path=None):
    path=DEFAULT if path is None else Path(path);p=read(path)
    require(p['schema']==SCHEMA and p['protocol_file']==str(path.resolve()),'Explicit C32 evaluation identity')
    require(p['limits']==LIMITS and p['endpoint_update']==32 and p['field_cap']==25600
            and p['optimizer_updates']==p['AD_calls']==0,'Fixed zero-update evaluation bounds')
    for b in (p['CE_lineage_binding'],p['C32_worker_binding'],p['C32_completion_binding']):
        require(file_binding(b['path'])==b,'Evaluation lineage metadata changed')
    ce=read(p['CE_lineage_binding']['path']);worker=read(p['C32_worker_binding']['path'])
    require(p['head_binding']==worker['snapshots'][32]['binding'] and p['head_sha256']==worker['snapshots'][32]['head_sha256'],
            'Exact actual trained C32 head')
    require(p['data']['development']==ce['data']['development'] and p['parent']==ce['parent']
            and p['parent_loader_source_bindings']==ce['source_bindings'],'Original opened support and E9 parent')
    expected=[]
    for i,row in enumerate(p['data']['development']):
        for seed in row['noise_seeds']:expected.append(dict(index=len(expected),source_index=i,
            identity={**{k:row[k] for k in ('clip','source_speaker_id','window_indices')},'seed':seed}))
    require(p['cases']==expected and len(expected)==16,'Exact complete evaluation schedule')
    require(type(p['execution_enabled']) is type(p['execution_ready']) is bool,'Typed evaluation flags')
    return p


def source_checks(p):
    require(p==load(p['protocol_file']),'Exact evaluation plan')
    for b in p['source_bindings']+[p['head_binding'],p['prior_metrics_binding']]:
        require(file_binding(b['path'])==b,'Frozen evaluation input/source changed')


def admit(p,b):
    require(p==load(p['protocol_file']) and p['execution_enabled'] is p['execution_ready'] is True,'C32 evaluation disabled before token/output/model')
    require(type(b) is dict and b['bytes']<=65536 and file_binding(b['path'])==b,'Separate evaluation start scope')
    a=read(b['path'])
    require(a['schema']=='c010_C32_zero_quality_start_v1' and a['source']=='direct_user_message'
            and a['intent']=='start_one_C32_zero_update_quality' and a['protocol_sha256']==digest(p)
            and type(a['user_instruction']) is str and bool(a['user_instruction'].strip())
            and a['field_cap']==25600 and a['updates']==0 and a['limits']==p['limits']
            and a['allow_retry'] is a['allow_extension'] is False,'One unchanged zero-update scope')


def scope_case(p,m):
    require(all(type(m[k]) is int for k in ('endpoint_update','actual_fields','optimizer_updates','backward_calls','label_payload_reads')),
            'Typed C32 step and counters')
    require(m['schema']=='c010_C32_zero_quality_case_v1' and m['endpoint_update']==32
            and m['head_sha256']==p['head_sha256'] and m['actual_fields']==1600
            and m['optimizer_updates']==m['backward_calls']==m['label_payload_reads']==0,'C32 case step/head/counters')
    require(type(m['index']) is int and 0<=m['index']<16 and m['identity']==p['cases'][m['index']]['identity'],'Exact C32 case identity')


def index_check(p,index,root,nonce):
    require(index['schema']=='c010_C32_zero_quality_index_v1' and index['protocol_sha256']==digest(p)
            and index['attempt_nonce']==nonce and index['origin']=='prospective_run'
            and len(index['cases'])==16 and {m['index'] for m in index['cases']}==set(range(16)),'Complete bound16 C32 captures')
    for m in index['cases']:
        scope_case(p,m)
        for key in ('component_manifest_binding','arrays_binding'):
            b=m[key];require(Path(root).resolve() in Path(b['path']).resolve().parents and file_binding(b['path'])==b,'In-attempt raw capture bytes')
        raw=read(m['component_manifest_binding']['path'])
        require(raw['status']=='COMPLETE_ZERO_UPDATE_CAPTURE' and raw['origin']=='prospective_capture'
                and raw['endpoint_update'] is None and raw['optimizer_updates']==raw['backward_calls']==0
                and raw['build_graph'] is False and raw['temporary_hooks_removed'] is True
                and raw['identity']==m['identity'] and raw['residual_sha256']==p['head_sha256']
                and raw['attempted_field_calls']==dict(reference=800,candidate=800),'Generic capture remains non-admitting and zero-update')
        require(raw['executor_counts']['stage_protected_values']==4569600
                and raw['executor_counts']['history_protected_values']==10080
                and raw['executor_counts']['committed_protected_values']==10080
                and raw['recomputed_protection']['protected_values_equal'] is True,'Whole live and archived protection coverage')
        require(raw['arrays_binding']=={k:m['arrays_binding'][k] for k in ('bytes','sha256')},'Raw component array binding')


def stage(p,path,sha,kind):
    token=await_release(path,sha,kind);admit(p,token['launch_admission']);source_checks(p)
    require(token['protocol_sha256']==digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==p['limits'],'Evaluation token scope')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=LiveResourceGuard(token,job)
    last=[float('-inf')];start=time.monotonic()
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Evaluation deadline/STOP')
        if kind=='scorer':require(now-start<p['limits']['CPU_scoring_seconds'],'CPU score deadline')
        if now-last[0]>=.25:guard.sample('worker_deadline');last[0]=now
        torch=sys.modules.get('torch')
        if kind=='worker' and torch is not None and torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes']
                    and torch.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'Evaluation GPU limits')
    try:
        if kind=='worker':generate(p,token,root,check)
        else:score(p,token,root,check)
    finally:job.close()


def generate(p,token,root,check):
    import psutil
    require(psutil.virtual_memory().available>=p['limits']['minimum_available_host_bytes'],'Evaluation startup host RAM')
    require(psutil.disk_usage(str(root)).free>=p['limits']['minimum_free_output_disk_bytes'],'Evaluation startup disk')
    import torch
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=p['limits']['minimum_free_GPU_bytes'],'Evaluation startup GPU')
    torch.cuda.reset_peak_memory_stats()
    from utils.c010_es_bound_inputs import load_original_parents,BoundInputs
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_arm_zero_update_pipeline import capture_zero_update_case,_tree_hash
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    e=None;hooks=[];cases=[];fields=[0];within=[0];failure=None;unchanged=False
    stream=(root/'field_events_v1.jsonl').open('x',encoding='utf-8',buffering=1)
    try:
        check();e=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['parent_loader_source_bindings']),check_budget=check)
        bundle=torch.load(p['head_binding']['path'],map_location='cpu',weights_only=True)
        require(bundle['step']==32 and _tree_hash(bundle['head'])==p['head_sha256'],'Restore exactly saved C32 head')
        e.residual.load_state_dict(bundle['head'],strict=True);del bundle
        inputs=BoundInputs(p,check_budget=check,read_receipt=lambda row:None)
        def tick(module,args):
            check();require(fields[0]<25600 and within[0]<1600,'No extra field or warmup')
            fields[0]+=1;within[0]+=1
            stream.write(json.dumps(dict(event='field',total=fields[0],case=len(cases),within_case=within[0]))+'\n')
        hooks=[m.register_forward_pre_hook(tick) for m in (e.reference,e.candidate)]
        for task in p['cases']:
            check();within[0]=0;row=p['data']['development'][task['source_index']]
            features,identity=inputs.conditions(dict(row,noise_seed=task['identity']['seed']),device=e.device)
            require(identity==task['identity'],'Explicit second lookup seed too')
            folder=root/'captures'/str(task['index'])
            raw=capture_zero_update_case(e,features,make_noise_schedule(1,identity['seed'],device=e.device),
                identity=identity,origin='prospective_capture',output_dir=folder,
                deadline_monotonic=token['worker_deadline'],cancelled=lambda:(root/'STOP').exists())
            require(within[0]==1600 and inputs.payload_reads==0 and raw['residual_sha256']==p['head_sha256'],'Complete condition-only C32 case')
            m=dict(schema='c010_C32_zero_quality_case_v1',index=task['index'],identity=identity,endpoint_update=32,
                head_sha256=p['head_sha256'],actual_fields=1600,optimizer_updates=0,backward_calls=0,label_payload_reads=0,
                component_manifest_binding=file_binding(folder/'capture_manifest_v1.json'),arrays_binding=file_binding(folder/'capture_arrays_v1.npz'))
            scope_case(p,m);cases.append(m);bounded_json(folder/'C32_case_lineage_v1.json',m);check()
        unchanged=_tree_hash(dict(e.residual.state_dict()))==p['head_sha256'] and model_hash(e.reference)==model_hash(e.candidate)==p['parent']['expected_model_state_sha256_from_archive']
        require(all(q.grad is None for m in (e.reference,e.candidate,e.residual) for q in m.parameters()),'No populated gradient buffers')
        require(unchanged and fields[0]==25600,'Frozen head and parents, whole field count')
        index=dict(schema='c010_C32_zero_quality_index_v1',protocol_sha256=digest(p),attempt_nonce=token['nonce'],origin='prospective_run',cases=cases)
        index_check(p,index,root,token['nonce']);bounded_json(root/'capture_index_v1.json',index);check()
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        for hook in hooks:hook.remove()
        stream.close()
        bounded_json(root/'generation_result_v1.json',dict(schema='c010_C32_generation_result_v1',protocol_sha256=digest(p),
            attempt_nonce=token['nonce'],failure=failure,actual_model_calls=fields[0],completed_cases=len(cases),
            optimizer_updates=0,backward_calls=0,label_payload_reads=0,head_and_parents_unchanged=unchanged,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0,
            elapsed_from_owner=time.monotonic()-token['start'],quality_evaluated=False))


def score(p,token,root,check):
    import os
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    require(not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'Separate CPU score process')
    import numpy as np
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_zero_update_pipeline import _read_capture_arrays,_verify_arrays,_numpy_hash
    from utils.c010_arm_screen_metrics import produce
    from utils.c010_es_control_evaluation import _metric,_core,_costs
    index=read(root/'capture_index_v1.json');index_check(p,index,root,token['nonce'])
    generation=read(root/'generation_result_v1.json')
    require(generation['failure'] is None and generation['actual_model_calls']==25600 and generation['completed_cases']==16
            and generation['head_and_parents_unchanged'],'Complete generation before labels')
    prior=read(p['prior_metrics_binding']['path'])['recipes']['C_original_full_nine_term']
    old={(x['clip'],x['seed']):x['baseline'] for x in prior}
    labels=[];inputs=BoundInputs(p,check_budget=check,read_receipt=labels.append);rows=[]
    for m in index['cases']:
        check();raw=read(m['component_manifest_binding']['path']);arrays=_read_capture_arrays(m['arrays_binding']['path'],np)
        protection=_verify_arrays(arrays,np);require(protection==raw['recomputed_protection'] and protection['protected_values_equal'],'Raw protection readback')
        noise=[{key:_numpy_hash(arrays[f'noise_{key}_{i}']) for key in ('initial','prefix')} for i in range(4)]
        require(hashlib.sha256(json.dumps(noise,sort_keys=True,separators=(',',':')).encode('utf-8')).hexdigest()==raw['noise_sha256'],'Noise readback')
        label=inputs.development_label(m['identity']);scores={}
        for name,track in (('baseline','reference'),('candidate','candidate')):
            scores[name]=produce(arrays[track+'_committed'][0],np.asarray(label['target']),
                {k:np.asarray(v) for k,v in label['statistics'].items()},label['source'],
                conditions_sha256=raw['conditions_sha256'],noise_sha256=raw['noise_sha256'])
            _metric(scores[name],name)
        require(scores['baseline']==old[m['identity']['clip'],m['identity']['seed']],'Exact old E9 reference metric parity')
        rows.append(dict(**m['identity'],endpoint_update=32,protected_values_equal=True,
            protected_coverage=dict(committed=10080,history=10080,stages=raw['executor_counts']['stage_protected_values']),**scores))
        del arrays;check()
    require(inputs.payload_reads==len(labels)==len(rows)==16,'Whole fixed CPU label/metric coverage')
    indexed={(r['clip'],r['seed']):r for r in rows}
    clips=[r['clip'] for r in p['data']['development']];seeds={r['clip']:r['noise_seeds'] for r in p['data']['development']}
    regressions,differences=_costs(indexed,'baseline','candidate');checks=_core(indexed,clips,seeds)
    decision=dict(schema='c010_C32_zero_quality_decision_v1',protocol_sha256=digest(p),attempt_nonce=token['nonce'],endpoint_update=32,
        gate_decision='REGRESSION_STOP' if regressions else 'DEVELOPMENT_SCREEN_PASS_ONLY' if all(x['passed'] for x in checks) else 'NO_MEANINGFUL_JOINT_GAIN_STOP',
        regressions=regressions,all_cost_differences=differences,benefit_checks=checks,
        quality_support='fixed opened8 sources x2 seeds, not independent confirmation',naturalness='NOT_MEASURED',
        old_E9_reference_metrics_exact=True,default_promotion=False,automatic_training_extension=False,
        producer_authenticated=False,optimizer_updates_during_evaluation=0,queued_actions=[])
    bounded_json(root/'paired_metrics_v1.json',dict(schema='c010_C32_zero_quality_metrics_v1',protocol_sha256=digest(p),
        attempt_nonce=token['nonce'],cases=rows,label_receipts=labels,CPU_label_reads=16,actual_model_calls=0,optimizer_updates=0))
    bounded_json(root/'quality_decision_v1.json',decision);check()


def run(p,output,authorization):
    admit(p,authorization);source_checks(p)
    auth=Path(authorization['path']);bounded_json(auth.with_name(auth.name+'.used.json'),dict(protocol_sha256=digest(p),authorization=authorization,automatic_retry=False))
    root=Path(output).resolve();root.mkdir(exist_ok=False)
    token=make_token(root,dict(protocol_sha256=digest(p),limits=p['limits']));token.update(protocol_file=p['protocol_file'],launch_admission=authorization)
    path=root/'owner_token_v1.json';bounded_json(path,token);sha=file_binding(path)['sha256']
    def command(mode):return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    job=WindowsJob(token['job_name']);guard=LiveResourceGuard(token,job);watch=None;failure=None;cpu_start=[None];pinned=None
    try:
        with (root/'watchdog_stdout.txt').open('x') as out,(root/'watchdog_stderr.txt').open('x') as err:
            watch=subprocess.Popen(command('watchdog'),cwd=ROOT,shell=False,stdin=subprocess.DEVNULL,stdout=out,stderr=err,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            prior=guard.sample
            def sample(kind='worker_deadline'):
                require(watch.poll() is None and time.monotonic()<token['worker_deadline'],'Evaluation watcher/whole deadline')
                if cpu_start[0] is not None:require(time.monotonic()-cpu_start[0]<p['limits']['CPU_scoring_seconds'],'Owner CPU stage deadline')
                return prior('worker_deadline')
            guard.sample=sample
            supervise_stage(command('worker'),'worker',token,path,job,cwd=ROOT,guard=guard)
            generation=read(root/'generation_result_v1.json');index=read(root/'capture_index_v1.json')
            require(generation['failure'] is None and generation['actual_model_calls']==25600 and generation['head_and_parents_unchanged'],'Generation receipt')
            require(generation['peak_GPU_allocated_bytes']<=p['limits']['GPU_allocated_bytes'] and generation['peak_GPU_reserved_bytes']<=p['limits']['GPU_reserved_bytes'],'Observed GPU peaks')
            index_check(p,index,root,token['nonce']);pinned=[file_binding(root/n) for n in ('capture_index_v1.json','generation_result_v1.json')]
            pinned += [b for m in index['cases'] for b in (m['component_manifest_binding'],m['arrays_binding'])]
            cpu_start[0]=time.monotonic();supervise_stage(command('scorer'),'scorer',token,path,job,cwd=ROOT,guard=guard)
            for b in pinned:require(file_binding(b['path'])==b,'Accepted generation changed during scoring')
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if job.members():job.terminate()
        end=time.monotonic()+10
        while job.members() and time.monotonic()<end:time.sleep(.05)
        remaining=sorted(job.members());(root/'OWNER_FINISHED').touch(exist_ok=False)
        if watch is not None:
            try:watch.wait(timeout=3)
            except subprocess.TimeoutExpired:
                watch.kill();watch.wait(timeout=5);failure=failure or dict(type='Cleanup',message='Forced evaluation watcher cleanup')
        job.close();life=dict(protocol_sha256=digest(p),attempt_nonce=token['nonce'],failure=failure,remaining_job_PIDs=remaining,
            resources_closed=not remaining and watch is not None and watch.returncode==0,
            owner_seconds=time.monotonic()-token['start'],peak_job_RSS_bytes=guard.peak_RSS,pinned_generation=pinned,queued_actions=[])
        bounded_json(root/'lifecycle_v1.json',life)
    require(failure is None and life['resources_closed'],'Evaluation STOP: no automatic retry')
    for mode in ('worker','scorer'):
        r=read(root/(mode+'_owner_receipt_v1.json'));require(r['failure'] is None and r['return_code']==0 and not Identity(**r['child']).alive(),'Exact stage process exited')
    source_checks(p);decision=read(root/'quality_decision_v1.json');metrics=read(root/'paired_metrics_v1.json')
    for item in (decision,metrics):
        require(item['protocol_sha256']==digest(p) and item['attempt_nonce']==token['nonce'],'Exact scored attempt')
    require(decision['endpoint_update']==32 and decision['optimizer_updates_during_evaluation']==0
            and metrics['CPU_label_reads']==len(metrics['cases'])==16
            and metrics['actual_model_calls']==metrics['optimizer_updates']==0,'Complete zero-update score receipt')
    require({(r['clip'],r['seed']) for r in metrics['cases']}=={(m['identity']['clip'],m['identity']['seed']) for m in p['cases']}
            and all(r['endpoint_update']==32 for r in metrics['cases']),'Exact C32 scoring support')
    complete=dict(schema='c010_C32_zero_quality_completion_v1',protocol_sha256=digest(p),attempt_nonce=token['nonce'],
        status='C32_ZERO_UPDATE_QUALITY_EVALUATION_COMPLETE',endpoint_update=32,actual_model_calls=25600,
        optimizer_updates=0,AD_calls=0,resources_closed=True,quality_decision=decision['gate_decision'],
        owner_seconds=time.monotonic()-token['start'],default_promotion=False,producer_authenticated=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('owner_token_v1.json','lifecycle_v1.json','generation_result_v1.json',
            'capture_index_v1.json','paired_metrics_v1.json','quality_decision_v1.json')])
    total,logs=output_sizes(root);extra=len(json.dumps(complete,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8'))
    require(time.monotonic()<token['owner_deadline'] and total+extra<=p['limits']['output_bytes'] and logs<=p['limits']['log_bytes'],'Evaluation completion publication bounds')
    bounded_json(root/'completion_v1.json',complete);print(json.dumps(complete),flush=True)


def test(p):
    import ast
    tree=ast.parse(Path(__file__).read_text(encoding='utf-8'))
    require(not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in
        ('Adam','AdamW','SGD','step','backward','zero_grad','grad') for n in ast.walk(tree)),'No optimizer/AD/update API')
    good=dict(schema='c010_C32_zero_quality_case_v1',index=0,identity=p['cases'][0]['identity'],endpoint_update=32,
        head_sha256=p['head_sha256'],actual_fields=1600,optimizer_updates=0,backward_calls=0,label_payload_reads=0)
    scope_case(p,good);checks=['correct_C32_logical_case_not_a_capture_or_quality_pass','no_optimizer_or_AD_API']
    changes=[('endpoint_update',8),('head_sha256','0'*64),('actual_fields',1599),('optimizer_updates',1),
        ('backward_calls',1),('label_payload_reads',1),('schema','c010_ce2_endpoint_capture_v1'),('identity',dict(good['identity'],seed=0))]
    for key,value in changes:
        bad=dict(good,**{key:value})
        try:scope_case(p,bad)
        except ValueError:checks.append('reject_'+key)
        else:raise AssertionError('Malformed C32 logical case accepted')
    try:admit(p,None)
    except ValueError:checks.append('disabled_before_start_scope')
    else:raise AssertionError('Disabled evaluation admitted')
    bounded_json(DEFAULT.parent/'targeted_metadata_checks_v1.json',dict(status='NEW_C32_LOGICAL_SCOPE_ONLY_PASS_NOT_REAL_RUNTIME',
        checks=checks,count=len(checks),model_calls=0,updates=0,AD_calls=0,raw_motion_or_label_reads=0,
        actual_capture_or_scorer_not_executed=True,old_suites_rerun=False,script_binding=file_binding(__file__)))
    print(json.dumps(dict(checks=len(checks),actual_model_calls=0,actual_updates=0)))


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);g=q.add_mutually_exclusive_group(required=True)
    for name in ('prepare','test','describe','run','worker','scorer','watchdog'):g.add_argument('--'+name,action='store_true')
    q.add_argument('--protocol',type=Path);q.add_argument('--out',type=Path);q.add_argument('--authorization',type=Path)
    q.add_argument('--token',type=Path);q.add_argument('--token-sha');a=q.parse_args()
    if a.prepare:prepare()
    else:
        p=load(a.protocol)
        if a.test:test(p)
        elif a.describe:print(json.dumps(dict(status=p['status'],execution_enabled=p['execution_enabled'],endpoint_update=32,updates=0,field_cap=25600)))
        else:
            require(p['execution_enabled'] is p['execution_ready'] is True,'Evaluation disabled before token/output/model')
            if a.run:run(p,a.out,None if a.authorization is None else file_binding(a.authorization))
            elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
            else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
