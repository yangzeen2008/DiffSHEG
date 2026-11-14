"""New two-view field behavior plus saved publication contract, CPU only."""
import copy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require


def main():
    start=time.monotonic();out=ROOT/'logs/c010_E32_history_base_feasibility_CPU_20261026'
    require(not out.exists(),'One exclusive new-component check, no sweep')
    import numpy as np
    import torch
    from utils.c010_reference_history_base_v1 import ReferenceHistoryBaseExecutor
    from utils.c010_arm_dual_executor import arm_coordinates
    torch.set_num_threads(1)
    arm=torch.tensor([*range(9,21),*range(75,87)]);protected=torch.tensor([i for i in range(192) if i not in set(arm.tolist())])
    require(tuple(arm.tolist())==arm_coordinates(),'Same existing 24 arm coordinates')
    calls=[0]
    class Parent(torch.nn.Module):
        def __init__(self):
            super().__init__();self.opt=SimpleNamespace(fixture=True)
            self.encoder_ges=torch.nn.Module();self.encoder_ges.out=torch.nn.Linear(192,141)
            with torch.no_grad():
                self.encoder_ges.out.weight.zero_();self.encoder_ges.out.bias.zero_()
                self.encoder_ges.out.weight[:,:141].copy_(torch.eye(141))
        def forward(self,x,timesteps,**kw):
            calls[0]+=1;h=hidden(x,kw['y']['gt'])
            return torch.cat([self.encoder_ges.out(h),h[...,141:]],dim=-1)
    class Head(torch.nn.Module):
        def forward(self,x):return x.index_select(-1,arm)*.01+.003
    def hidden(x,h):return x+.2*h+.3*x*h+.1*x.mean(dim=1,keepdim=True)
    parent=Parent();e=SimpleNamespace(reference=parent,candidate=copy.deepcopy(parent),residual=Head(),arm=arm,protected=protected,device=torch.device('cpu'))
    adapter=ReferenceHistoryBaseExecutor(e,copy.deepcopy(parent));adapter._install()
    checks=0;head_view_difference=False;reference_outputs=[]
    def equal(a,b,message):
        nonlocal checks
        checks+=1;require(torch.equal(a,b),message)
    try:
        with torch.no_grad():
            for group in range(2):
                rh=torch.zeros(1,34,192);ch=rh.clone();mask=torch.zeros_like(rh,dtype=torch.bool)
                if group:mask[:,:20]=True;ch[:,:20,arm]=.2
                rfree=torch.arange(34*192,dtype=torch.float32).reshape(1,34,192)/1000
                cfree=rfree.clone();cfree[:,:,arm]+=.02
                rows=[]
                for t in (1.,.99,.99,.98):
                    noise=torch.full_like(rh,.1)
                    rx=torch.where(mask,(1-t)*rh+t*noise,rfree)
                    cx=torch.where(mask,(1-t)*ch+t*noise,cfree)
                    rows.append((t,rx,cx))
                for t,rx,cx in rows:
                    kw=dict(timesteps=torch.tensor([t*1000]),y=dict(gt=rh,outpainting_mask=mask))
                    before=rx.clone();actual=e.reference(rx,**kw)
                    equal(actual,hidden(rx,rh),'Reference field unchanged')
                    equal(rx,before,'Reference input unchanged');reference_outputs.append(actual.clone())
                for t,rx,cx in rows:
                    kw=dict(timesteps=torch.tensor([t*1000]),y=dict(gt=ch,outpainting_mask=mask))
                    before=cx.clone();history=ch.clone()
                    hook=e.candidate.encoder_ges.out.register_forward_hook(lambda m,a,o:o.index_add(-1,arm,e.residual(a[0])))
                    try:actual=e.candidate(cx,**kw)
                    finally:hook.remove()
                    own=hidden(cx,ch);delta=own.index_select(-1,arm)*.01+.003
                    mixed=torch.where(mask,rx,cx);base=hidden(mixed,rh)
                    old=own.index_add(-1,arm,delta)
                    expected=old.index_copy(-1,arm,base.index_select(-1,arm)+delta)
                    equal(actual,expected,'Reference-context base plus exactly own-context residual')
                    equal(actual.index_select(-1,protected),old.index_select(-1,protected),'Non-arm field untouched')
                    equal(cx,before,'Physical known/free state untouched');equal(ch,history,'Own publication history untouched')
                    if group==0:equal(actual,old,'Identical histories make field exactly old field')
                    else:
                        query_head=base.index_select(-1,arm)*.01+.003
                        head_view_difference |= not torch.equal(query_head,delta)
            require(head_view_difference,'Fixture distinguishes head history from base history')
            require(adapter.counts==dict(reference=8,candidate_own=8,auxiliary_attempted=8,auxiliary_completed=8) and calls[0]==24,'Exact new synthetic call accounting')
    finally:adapter._remove()
    require(not any(m._forward_hooks or m._forward_pre_hooks for model in (e.reference,e.candidate,e.residual,adapter.query) for m in model.modules()),'All new observer/replacement hooks removed')
    # This new component is deliberately inference-only, even before a parent call.
    rejected=False
    try:adapter.run(None,None,deadline_monotonic=time.monotonic()+1,build_graph=True)
    except ValueError:rejected=True
    require(rejected and calls[0]==24,'Graph request rejected before any new calls')
    actual=ROOT/'logs/c010_E32_state_history_20261026/actual_run'
    life=json.loads((actual/'lifecycle_v1.json').read_text('utf8'));require(life['resources_closed'],'Read only closed successful worker arrays')
    capture=actual/'capture/capture_arrays_v1.npz';handoffs=[]
    with np.load(capture,allow_pickle=False) as z:
        for w in range(1,4):
            rp,cp=z[f'reference_prefix_{w}'],z[f'candidate_prefix_{w}']
            require(np.array_equal(cp[:,:20],z[f'candidate_window_{w-1}'][:,10:30]),'Original own published-history relation')
            require(np.array_equal(rp[:,:20],z[f'reference_window_{w-1}'][:,10:30]),'Independent original reference-history relation')
            delta=cp[0,:20][:,arm.tolist()].astype(np.float64)-rp[0,:20][:,arm.tolist()].astype(np.float64)
            handoffs.append(dict(window=w,own_prefix_matches_previous_commit=True,direct_reference_replacement_would_preserve_own_prefix=not np.any(delta),
                normalized_arm_history_RMS=float(np.sqrt(np.mean(delta*delta))),maximum_absolute_difference=float(np.max(np.abs(delta)))))
    require(all(not h['direct_reference_replacement_would_preserve_own_prefix'] for h in handoffs),'Actual previous candidate histories differ at all three handoffs')
    require(not torch.cuda.is_initialized(),'No CUDA or real parent/checkpoint loaded')
    out.mkdir(exist_ok=False)
    result=dict(status='NEW_TWO_VIEW_PARENT_FIELD_CPU_FEASIBILITY_PASS_REAL_QUALITY_NOT_RUN',
        synthetic_parent_calls=24,synthetic_value_checks=checks,head_own_view_distinguished=True,graph_request_rejected_before_calls=True,
        hooks_removed=True,model_checkpoint_reads=0,real_model_calls=0,new_real_sampling=0,AD=0,updates=0,label_reads=0,
        CPU_seconds=time.monotonic()-start,actual_old_handoffs=handoffs,
        future_fixed_case_parent_fields=2400,quality_evaluated=False,execution_enabled=False,queued_actions=[],
        bindings=[file_binding(capture),file_binding(actual/'lifecycle_v1.json'),file_binding(Path(__file__)),file_binding(ROOT/'utils/c010_reference_history_base_v1.py')])
    bounded_json(out/'feasibility_v1.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='bindings'},ensure_ascii=False))


if __name__=='__main__':main()
