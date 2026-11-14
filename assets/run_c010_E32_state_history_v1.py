"""One fixed E32 state/history four-corner replay, zero updates/labels, disabled by default."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import (bounded_json,file_binding,require,make_token,python_command,
    WindowsJob,Identity,await_release,supervise_stage,watchdog,output_sizes)
from utils.c010_pinned_output_scan_v2 import FastLiveResourceGuard

RUN=ROOT/'logs/c010_E32_authorized_single_20261026T060759Z'
OUT=ROOT/'logs/c010_E32_state_history_20261026'
DEFAULT=OUT/'disabled_protocol_v1.json'
FLAGS=('execution_enabled','execution_ready')
LIMITS=dict(owner_seconds=600,worker_seconds=540,watchdog_seconds=570,CPU_scoring_seconds=120,
    worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
    minimum_available_host_bytes=12<<30,minimum_free_GPU_bytes=9<<30,
    minimum_free_output_disk_bytes=1<<30,output_bytes=128<<20,log_bytes=8<<20)


def read(path):
    path=Path(path);require(path.stat().st_size<8<<20,'Bounded trace metadata')
    return json.loads(path.read_text(encoding='utf8'))


def digest(p):return hashlib.sha256(json.dumps(p,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def build(path):
    q=read(RUN/'enabled_quality_protocol_v2.json');index=read(RUN/'quality_actual/capture_index_v1.json')
    complete=read(RUN/'quality_actual/completion_v1.json');require(complete['resources_closed'],'Completed old fixed16')
    case=index['cases'][0];require(case['index']==0 and case['identity']==q['cases'][0]['identity'],'First pre-existing case, no quality-based selection')
    paths=[ROOT/'utils/c010_E32_stage_observer_v1.py', ROOT/'utils/c010_arm_dual_executor.py',
        ROOT/'paper-workbench/records/2026-10-26-c010-E32-state-history-separation-design.md',
        ROOT/'logs/c010_E32_stage_trace_20261026/actual_run/trace_arrays_v1.npz',
        ROOT/'logs/c010_E32_stage_trace_20261026/actual_run/completion_v1.json',RUN/'enabled_quality_protocol_v2.json',RUN/'quality_actual/completion_v1.json',
        RUN/'quality_actual/capture_index_v1.json',Path(__file__),ROOT/'utils/c010_E32_state_history_observer_v1.py',
        ROOT/'assets/run_c010_E32_quality_v2.py',ROOT/'assets/run_c010_ODE_trace_v1.py',
        ROOT/'paper-workbench/records/2026-10-22-c010-actual-ODE-stage-localization.md',OUT/'CPU_new_observation_v1.json']
    bindings=[file_binding(x) for x in paths]+q['local_bindings']+q['source_bindings']
    bindings += [case['arrays_binding'],case['component_manifest_binding'],q['endpoint']['snapshot']['binding'],q['endpoint']['completion_binding']]
    bindings=list({b['path']:b for b in bindings}.values())
    return dict(schema='c010_E32_state_history_protocol_v1',protocol_file=str(Path(path).resolve()),
        execution_enabled=False,execution_ready=False,training_authorized=False,AD=0,updates=0,field_cap=3200,
        limits=LIMITS,parent=q['parent'],source_bindings=q['parent_loader_source_bindings'],
        data=q['data'],arm_coordinates=q['arm_coordinates'],endpoint=q['endpoint'],case=case,
        input_bindings=bindings,automatic_retry=False,automatic_extension=False,quality_evaluated=False,
        stage_contribution_scope='Actual on-path four-corner contrasts; 1600 original plus 1600 isolated cross fields. No alternative integration.',
        independent_confirmation=False,queued_actions=[])


def load(path):
    p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Only explicit trace flags may differ')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed flags')
    return p


def sources(p):
    require(p==load(p['protocol_file']),'Exact trace plan')
    for b in p['input_bindings']:require(file_binding(b['path'])==b,'Trace source changed')


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'Disabled before model or output')
    require(file_binding(scope['path'])==scope and scope['bytes']<65536,'Own bound single trace start')
    a=read(scope['path']);require(a['schema']=='c010_E32_state_history_start_v1' and a['source']=='direct_user_message'
        and a['intent']=='one_fixed_E32_state_history_contrast' and a['user_instruction'] and a['protocol_sha256']==digest(p)
        and a['limits']==LIMITS and a['fields']==3200 and a['AD']==a['updates']==0
        and a['allow_retry'] is a['allow_extension'] is False,'One exact zero-update scope')


def journal_accounting(path):return dict(status='NO_PRECISE_FORWARD_COMPLETION_FROM_MISSING_JOURNAL',automatic_retry=False)


# Compile the unchanged accepted owner function with this entrypoint and plan.
# No old globals or old source files are mutated, no lifecycle suite is rerun.
C=SimpleNamespace(digest=digest,read=read,journal_accounting=journal_accounting)
_owner_path=ROOT/'assets/run_c010_E32_quality_v2.py'
_node=next(x for x in ast.parse(_owner_path.read_text('utf8')).body if isinstance(x,ast.FunctionDef) and x.name=='owned')
exec(compile(ast.fix_missing_locations(ast.Module(body=[_node],type_ignores=[])),str(_owner_path),'exec'),globals())


def prepare():
    require(not OUT.exists(),'Exclusive new trace, no retry')
    import copy
    import numpy as np
    import torch
    from utils.c010_E32_state_history_observer_v1 import Observer
    class Parent(torch.nn.Module):
        def __init__(self):
            super().__init__();self.opt=SimpleNamespace(fixture=True)
            self.encoder_ges=torch.nn.Module();self.encoder_ges.out=torch.nn.Linear(192,141)
            with torch.no_grad():
                self.encoder_ges.out.weight.zero_();self.encoder_ges.out.bias.zero_()
                self.encoder_ges.out.weight[:,:141].copy_(torch.eye(141))
        def forward(self,x,timesteps,**kwargs):
            h=kwargs['y']['gt'];v=x+.2*h+.3*x*h+.1*x.mean(dim=1,keepdim=True)
            return torch.cat([self.encoder_ges.out(v),v[...,141:]],-1)
    class Residual(torch.nn.Module):
        def forward(self,x):return x[...,:24]*0+.01
    arm=torch.tensor([*range(9,21),*range(75,87)])
    reference=Parent()
    e=SimpleNamespace(reference=reference,candidate=copy.deepcopy(reference),residual=Residual(),arm=arm,
        protected=torch.tensor([i for i in range(192) if i not in set(arm.tolist())]),device=torch.device('cpu'))
    observer=Observer(e,copy.deepcopy(reference),lambda:None);observer.attach()
    rx=torch.arange(34*192,dtype=torch.float32).reshape(1,34,192)/1000
    cx=rx.clone();cx[:,:,arm]+=.1
    rh=torch.zeros_like(rx);ch=rh.clone();ch[:,:20,arm]=.2
    mask=torch.zeros_like(rx,dtype=torch.bool);mask[:,:20]=True
    cx=torch.where(mask,ch, cx);rx=torch.where(mask,rh,rx)
    # Protected coordinates must retain the same prefix in both inputs.
    def pure(x,h):
        v=x+.2*h+.3*x*h+.1*x.mean(dim=1,keepdim=True)
        return v
    for branch,model in enumerate((e.reference,e.candidate)):
        x,h=(rx,rh) if branch==0 else (cx,ch)
        for t in (1.,.99,.99,.98):
            handle=None
            if branch==1:handle=model.encoder_ges.out.register_forward_hook(lambda m,a,o:o.index_add(-1,e.arm,e.residual(a[0])))
            try:actual=model(x,timesteps=torch.tensor([t*1000]),y=dict(gt=h,outpainting_mask=mask))
            finally:
                if handle is not None:handle.remove()
            expected=pure(x,h)
            if branch==1:expected=expected.index_add(-1,e.arm,torch.full((1,34,24),.01))
            require(torch.equal(actual,expected),'New observer leaves synthetic trajectory unchanged')
    observer.remove()
    for name,a,b,h in [('field_CR',cx,rx,rh),('field_RC',rx,cx,ch)]:
        expected=pure(torch.where(mask,b,a),h)[0].index_select(-1,arm).detach().numpy()
        require(np.array_equal(observer.extra[name][0,0],np.repeat(expected[None],4,axis=0)),'Correct joint known-state/history exchange')
    rr=pure(rx,rh)[0].index_select(-1,arm).detach().numpy().astype(np.float64)
    cc=pure(cx,ch)[0].index_select(-1,arm).detach().numpy().astype(np.float64)
    cr=observer.extra['field_CR'][0,0,0].astype(np.float64);rc=observer.extra['field_RC'][0,0,0].astype(np.float64)
    S,H,I=cr-rr,rc-rr,cc-cr-rc+rr
    require(np.max(np.abs(cc-rr-S-H-I))<1e-12 and np.any(I),'Nonlinear interaction retained and exact four-corner closure')
    require(observer.count==[4,4] and observer.cross_count==observer.cross_attempted==8,'Exactly eight new synthetic cross queries')
    require(not torch.cuda.is_initialized(),'CPU fixture only')
    OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'CPU_new_observation_v1.json',dict(status='NEW_HISTORY_PACKAGE_EXCHANGE_NO_MUTATION_AND_INTERACTION_PASS',
        synthetic_parent_calls=16,real_E9_calls=0,AD=0,updates=0,CUDA_initialized=False,
        reused_owner_binding=file_binding(_owner_path),owner_AST_sha256=hashlib.sha256(ast.dump(_node,include_attributes=False).encode()).hexdigest(),
        source_bindings=[file_binding(Path(__file__)),file_binding(ROOT/'utils/c010_E32_state_history_observer_v1.py')]))
    bounded_json(DEFAULT,build(DEFAULT));sources(load(DEFAULT));print('ONE_FIXED_E32_TRACE_PREPARED_DISABLED')


def worker(p,token,root,check):
    import psutil
    require(psutil.virtual_memory().available>=LIMITS['minimum_available_host_bytes'] and psutil.disk_usage(str(root)).free>=LIMITS['minimum_free_output_disk_bytes'],'Host/disk floors')
    import numpy as np
    import torch
    require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=LIMITS['minimum_free_GPU_bytes'],'GPU floor')
    torch.cuda.reset_peak_memory_stats()
    from utils.c010_es_bound_inputs import load_original_parents,BoundInputs
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_arm_zero_update_pipeline import capture_zero_update_case,_tree_hash
    from utils.c010_E32_state_history_observer_v1 import Observer
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    e=observer=None;failure=None;equal=0;trace=None;labels=0;unchanged=False;old_trace_equal=0
    try:
        e=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['source_bindings']),check_budget=check)
        snap=p['endpoint']['snapshot'];bundle=torch.load(snap['binding']['path'],map_location='cpu',weights_only=True)
        require(bundle['step']==32 and _tree_hash(bundle['head'])==snap['head_sha256'],'Own fixed E32 head')
        e.residual.load_state_dict(bundle['head'],strict=True);del bundle
        inputs=BoundInputs(p,check_budget=check,read_receipt=lambda r:None)
        row=p['data']['development'][0];identity=p['case']['identity']
        features,observed=inputs.conditions(dict(row,noise_seed=identity['seed']),device=e.device)
        require(observed==identity,'Exactly the fixed first case')
        import copy
        query=copy.deepcopy(e.reference)
        observer=Observer(e,query,check);observer.attach()
        raw=capture_zero_update_case(e,features,make_noise_schedule(1,identity['seed'],device=e.device),
            identity=identity,origin='prospective_capture',output_dir=root/'capture',deadline_monotonic=token['worker_deadline'],cancelled=lambda:(root/'STOP').exists())
        observer.remove();require(observer.count==[800,800] and observer.cross_count==observer.cross_attempted==1600,'Exact original and cross fields')
        trace=observer.export(root/'trace_arrays_v1.npz',torch.linspace(1.,0.,51,device=e.device,dtype=torch.float32).cpu().numpy())
        with np.load(p['case']['arrays_binding']['path'],allow_pickle=False) as old,np.load(root/'capture/capture_arrays_v1.npz',allow_pickle=False) as new:
            require(set(old.files)==set(new.files) and len(old.files)==34,'All original arrays')
            for name in old.files:require(np.array_equal(old[name],new[name]),'Observer changed original capture array: '+name);equal+=1
        with np.load(ROOT/'logs/c010_E32_stage_trace_20261026/actual_run/trace_arrays_v1.npz',allow_pickle=False) as old_trace,np.load(trace['path'],allow_pickle=False) as new_trace:
            require(len(old_trace.files)==8,'Exact old trace keys')
            for name in old_trace.files:
                require(old_trace[name].dtype==new_trace[name].dtype and old_trace[name].shape==new_trace[name].shape and old_trace[name].tobytes()==new_trace[name].tobytes(),'Old stage trace byte parity: '+name)
                old_trace_equal+=1
        old=read(p['case']['component_manifest_binding']['path'])
        require(all(raw[k]==old[k] for k in ['conditions_sha256','noise_sha256','residual_sha256']),'Exact replay provenance')
        labels=inputs.payload_reads;require(labels==0,'No labels in observation')
        unchanged=_tree_hash(e.residual.state_dict())==snap['head_sha256'] and model_hash(e.reference)==model_hash(e.candidate)==p['parent']['expected_model_state_sha256_from_archive']
        unchanged=unchanged and model_hash(query)==p['parent']['expected_model_state_sha256_from_archive']
        require(unchanged and all(x.grad is None for m in [e.reference,e.candidate,e.residual,query] for x in m.parameters()),'No state/gradient changes')
        check()
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        if observer is not None:observer.remove()
        bounded_json(root/'generation_result_v1.json',dict(status='ACTUAL_STAGE_TRACE_COMPLETE_NOT_QUALITY' if failure is None else 'STAGE_TRACE_STOP',
            failure=failure,protocol_sha256=digest(p),attempt_nonce=token['nonce'],fields=0 if observer is None else sum(observer.count)+observer.cross_count,
            returned_parent_fields=0 if observer is None else sum(observer.count)+observer.cross_count,arrays_equal_to_original=equal,trace_binding=trace,
            AD=0,updates=0,label_payload_reads=labels,states_unchanged=unchanged,
            peak_GPU_allocated_bytes=torch.cuda.max_memory_allocated(),peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved()))


def stage(p,path,sha,kind):
    token=await_release(path,sha,kind);admit(p,token['launch_scope']);sources(p)
    require(token['protocol_sha256']==digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==p['limits'],'Exact trace owner token')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=FastLiveResourceGuard(token,job);last=[-math.inf];start=time.monotonic()
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Shared trace bound/STOP')
        if kind=='scorer':require(now-start<LIMITS['CPU_scoring_seconds'],'CPU stage readback bound')
        if now-last[0]>=.25:guard.sample();last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=LIMITS['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=LIMITS['GPU_reserved_bytes'],'GPU caps')
    try:
        if kind=='worker':worker(p,token,root,check)
        else:
            os.environ['CUDA_VISIBLE_DEVICES']='-1'
            child=read(root/'worker_owner_receipt_v1.json');require(child['return_code']==0 and not Identity(**child['child']).alive(),'Worker normally exited before CPU arrays')
            from utils.c010_E32_state_history_observer_v1 import analyze
            result=analyze(p,root,check);check();sources(p)
            bounded_json(root/'CPU_analysis_receipt_v1.json',dict(status=result['status'],protocol_sha256=digest(p),attempt_nonce=token['nonce'],analysis_binding=file_binding(root/'stage_analysis_v1.json'),AD=0,updates=0))
    finally:job.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True)
    for n in ['prepare','run','worker','scorer','watchdog']:mode.add_argument('--'+n,action='store_true')
    for n in ['protocol','out','scope','token']:parser.add_argument('--'+n,type=Path)
    parser.add_argument('--token-sha');a=parser.parse_args()
    if a.prepare:prepare();return
    p=load(a.protocol or DEFAULT)
    require(all(p[k] is True for k in FLAGS),'Trace default disabled before scope/output/model')
    if a.run:
        scope=file_binding(a.scope);admit(p,scope);sources(p)
        bounded_json(a.scope.with_name(a.scope.name+'.used.json'),dict(scope=scope,protocol_sha256=digest(p),automatic_retry=False))
        token=owned(p,a.out,scope);root=Path(token['output_dir']);sources(p)
        g=read(root/'generation_result_v1.json');r=read(root/'CPU_analysis_receipt_v1.json')
        require(g['failure'] is None and g['fields']==3200 and g['arrays_equal_to_original']==34 and g['old_trace_arrays_equal']==8 and g['cross_fields']==1600 and g['states_unchanged']
            and r['protocol_sha256']==g['protocol_sha256']==digest(p) and r['attempt_nonce']==g['attempt_nonce']==token['nonce'],'Complete actual trace chain')
        total,logs=output_sizes(root)
        require(time.monotonic()<token['owner_deadline'] and total+(1<<16)<LIMITS['output_bytes'] and logs<LIMITS['log_bytes'],'Bounded trace completion publication')
        bounded_json(root/'completion_v1.json',dict(status='ONE_FIXED_E32_STATE_HISTORY_CONTRAST_AND_CPU_ACCOUNTING_COMPLETE',fields=3200,AD=0,updates=0,
            resources_closed=True,protocol_sha256=digest(p),attempt_nonce=token['nonce'],quality_evaluated=False,queued_actions=[],
            bindings=[file_binding(root/n) for n in ['generation_result_v1.json','CPU_analysis_receipt_v1.json','stage_analysis_v1.json','lifecycle_v1.json']]))
        print('ONE_FIXED_E32_STAGE_TRACE_COMPLETE')
    elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
    else:
        t=read(a.token);admit(p,t['launch_scope']);require(t['protocol_sha256']==digest(p),'Own trace watchdog')
        bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))


if __name__=='__main__':main()
