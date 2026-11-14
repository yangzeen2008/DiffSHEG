"""Replay new Adam reader on existing E16->32, without a new update.

Only four schedule expressions are adapted. Absolute Adam exponents, clipping,
moment/delta equations and tolerances stay byte-for-byte unchanged. This is not
an audit of future33->64, C gradients, GPU restoration or motion quality.
"""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_ce64_runtime_v2 as R
from utils.c010_es_owned_process import bounded_json,file_binding,require

OUT=ROOT/'logs/c010_CE64_saved_Adam_reader_CPU_20261026'


def main():
    os.environ['CUDA_VISIBLE_DEVICES']='-1';start=time.monotonic()
    require(not OUT.exists(),'Exclusive new reader replay, never repeat old scoring')
    p=R.load();require(not any(p[k] for k in R.FLAGS),'All actual execution disabled')
    from utils import c010_ce64_score_v2 as reader
    worker_path=R.OLD_E/'learning_actual/worker_result_v1.json'
    prior_path=R.OLD_E/'learning_actual/CPU_readback_v1.json'
    worker=R.read(worker_path);prior=R.read(prior_path)
    require(worker['failure'] is None and worker['origin']=='prospective_learning'
        and prior['status']=='E32_ROUNDOFF_AWARE_ADAM_READBACK_PASS_NOT_QUALITY','Previously completed real learning artifacts')
    w=dict(snapshots=copy.deepcopy(worker['snapshots'][16:]),gradient_traces=copy.deepcopy(worker['gradient_traces'][16:]))
    require([x['step'] for x in w['snapshots']]==list(range(16,33))
        and [x['step'] for x in w['gradient_traces']]==list(range(17,33)),'Actual saved nonzero-moment interval')
    fixture_plan=copy.deepcopy(p);fixture_plan['start_snapshots']['E']=copy.deepcopy(w['snapshots'][0])
    source_path=ROOT/'utils/c010_ce64_score_v2.py';source=source_path.read_text('utf8')
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='audit_family')
    native=ast.get_source_segment(source,node);adapted=native
    edits=[('list(range(32,65))','list(range(16,33))'),('list(range(33,65))','list(range(17,33))'),
        ('if step==32:','if step==16:'),('step-33','step-17')]
    for old,new in edits:
        require(adapted.count(old)==1,'One explicit schedule edit only: '+old)
        adapted=adapted.replace(old,new)
    restored=adapted
    for old,new in reversed(edits):restored=restored.replace(new,old)
    require(restored==native,'Math, absolute bias exponents and tolerances unchanged')
    namespace=dict(reader.__dict__)
    exec(compile(adapted,'<CPU_saved_E16_to32_reader_only>','exec'),namespace)
    audit=namespace['audit_family']
    bindings=[file_binding(Path(__file__)),file_binding(R.DEFAULT),file_binding(source_path),file_binding(worker_path),file_binding(prior_path)]
    bindings += [x['binding'] for x in w['snapshots']+w['gradient_traces']]
    for b in bindings:require(file_binding(b['path'])==b,'Exact original reader and selected saved artifacts')
    OUT.mkdir(exist_ok=False)
    sha=lambda s:hashlib.sha256(s.encode('utf8')).hexdigest()
    bounded_json(OUT/'fixture_plan_v1.json',dict(status='SAVED_E16_TO32_NEW_READER_REPLAY_ONLY',bindings=bindings,
        native_function_sha256=sha(native),fixture_function_sha256=sha(adapted),schedule_only_edits=edits,
        saved_initial_step=16,saved_update_steps=list(range(17,33)),new_updates=0,development_label_parses=0,
        CPU_seconds=60,RSS_bytes=1<<30,real_CE64='NOT_EVALUATED',execution_enabled=False,queued_actions=[]))
    import numpy as np
    import psutil
    import torch
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    peak=[0];loads=[0];injected=[0]
    def check():
        peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        require(time.monotonic()-start<60 and peak[0]<1<<30,'Reader replay60s/1GiB')
    real_load=torch.load
    def observed_load(*args,**kwargs):
        check();loads[0]+=1
        return real_load(*args,**kwargs)
    def forbidden(*args,**kwargs):raise AssertionError('No backward or optimizer step permitted')
    root=worker_path.parent
    with patch.object(torch,'load',observed_load),patch.object(torch.optim.Adam,'step',forbidden),\
        patch.object(torch.autograd,'backward',forbidden),patch.object(torch.autograd,'grad',forbidden):
        positive=audit(fixture_plan,root,'E',w,check)
        require(positive['block_steps']==64,'All16 saved transitions/four blocks read numerically')
        initial=torch.load(w['snapshots'][0]['binding']['path'],map_location='cpu',weights_only=True)
        require(all(float(s['step'])==16 and bool(torch.count_nonzero(s['exp_avg']))
            and bool(torch.count_nonzero(s['exp_avg_sq'])) for s in initial['optimizer']['state'].values()),'All four start with real nonzero moment history')
        current=torch.load(w['snapshots'][1]['binding']['path'],map_location='cpu',weights_only=True)
        gradient=torch.load(w['gradient_traces'][0]['binding']['path'],map_location='cpu',weights_only=True)
        rejected=[]
        for mode in ('gradient_step_reset','wrong_first_moment','bias_correction_restarted_at_one'):
            bad_w=copy.deepcopy(w)
            if mode=='gradient_step_reset':
                bad=copy.deepcopy(gradient);bad['step']=1;target=Path(w['gradient_traces'][0]['binding']['path'])
                expected='Absolute gradient step'
            else:
                bad=copy.deepcopy(current);target=Path(w['snapshots'][1]['binding']['path'])
                if mode=='wrong_first_moment':
                    bad['optimizer']['state'][0]['exp_avg']+=.25
                    expected='Original roundoff-aware first-moment rule'
                else:
                    b1,b2=p['optimizer']['betas'];lr=p['optimizer']['learning_rate'];eps=p['optimizer']['eps']
                    # Fault injection retains step17/moments but incorrectly uses
                    # bias exponent1 for the parameter delta. No optimizer runs.
                    for i,name in enumerate(R.NAMES):
                        st=current['optimizer']['state'][i]
                        m=st['exp_avg'].numpy().astype(np.float64);v=st['exp_avg_sq'].numpy().astype(np.float64)
                        head=initial['head'][name].numpy().astype(np.float64)
                        bad['head'][name]=torch.from_numpy((head-lr*(m/(1-b1))/(np.sqrt(v/(1-b2))+eps)).astype(np.float32))
                    bad_w['snapshots'][1]['head_sha256']=_tree_hash(bad['head'])
                    expected='Unchanged second-moment/parameter-delta tolerance'
            before=injected[0]
            def fault_load(path,*args,**kwargs):
                value=observed_load(path,*args,**kwargs)
                if Path(path)==target:
                    injected[0]+=1
                    return copy.deepcopy(bad)
                return value
            try:
                with patch.object(torch,'load',fault_load):audit(fixture_plan,root,'E',bad_w,check)
            except ValueError as exc:
                require(str(exc)==expected and injected[0]==before+1,'Specific new numeric reader rejection')
                rejected.append(dict(fault=mode,reason=str(exc),in_memory_injection_after_verified_file_load=True))
            else:raise AssertionError('Numeric reader accepted '+mode)
    require(not torch.cuda.is_initialized() and not torch.is_grad_enabled()
        and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'CPU tensor reader only, no model or trainer')
    for b in bindings:require(file_binding(b['path'])==b,'All saved artifacts and producers remain unchanged')
    check()
    report=dict(status='NEW_READER_SAVED_E16_TO32_COMPATIBILITY_PASS_NOT_FUTURE64',
        actual_saved_step_range=[16,32],actual_saved_transitions=16,snapshots_read_in_positive_case=17,
        gradient_traces_read_in_positive_case=16,independent_block_steps=64,
        maximum_unchanged_gate_relative_error=positive['maximum_unchanged_gate_relative_error'],
        four_initial_nonzero_moment_histories=True,schedule_only_edits=edits,math_and_absolute_exponents_unchanged=True,
        rejected_faults=rejected,all_original_bindings_preserved=True,total_small_tensor_container_parses=loads[0],
        actual_E9_fields=0,actual_AD=0,actual_optimizer_steps=0,development_label_parses=0,new_sampling=0,
        CUDA_initialized=False,real_C_gradient_readback='NOT_EVALUATED',real_33_to64_readback='NOT_EVALUATED',
        real_GPU_resume='NOT_EVALUATED',quality='NOT_EVALUATED',CPU_seconds=time.monotonic()-start,peak_RSS_bytes=peak[0],
        flags={k:p[k] for k in R.FLAGS},scope_created=False,queued_actions=[],
        bindings=[file_binding(Path(__file__)),file_binding(OUT/'fixture_plan_v1.json'),file_binding(R.DEFAULT)])
    bounded_json(OUT/'result_v1.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('bindings','schedule_only_edits','rejected_faults')},ensure_ascii=False))


if __name__=='__main__':main()
