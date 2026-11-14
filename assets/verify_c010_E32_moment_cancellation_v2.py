"""New cancellation regression only; no old controller/interface suite."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import copy
import json
import os
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require


def main():
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    q=argparse.ArgumentParser();q.add_argument('--out',required=True,type=Path);a=q.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    import numpy as np
    import torch
    from utils import c010_e32_runtime_v2 as C
    from utils.c010_e32_readback_v2 import first_moment_error,audit_saved,RealPorts
    from utils.c010_e32_real_ports_v1 import audit_saved as original_reader
    require(not torch.cuda.is_initialized(),'New CPU-only cancellation regression')
    p=C.build(a.out/'never_enabled.json');rows=[];rejects=0;bad_rejected=0
    for first in (.01,.001,.0001):
        par=torch.nn.Parameter(torch.tensor([.02],dtype=torch.float32))
        opt=torch.optim.Adam([par],lr=2e-5,betas=(.9,.999),eps=1e-8,foreach=False)
        par.grad=torch.tensor([first],dtype=torch.float32);opt.step()
        m0=float(opt.state[par]['exp_avg']);g=float(np.float32(-.9*m0/.1))
        left=.9*m0;right=.1*g;expected=left+right
        par.grad=torch.tensor([g],dtype=torch.float32);opt.step();actual=float(opt.state[par]['exp_avg'])
        old_error=abs(actual-expected)/max(abs(expected),1e-20)
        old_reject=bool(old_error>np.sqrt(np.finfo(np.float32).eps));rejects+=int(old_reject)
        new=first_moment_error(np,[actual],np.array([expected]),[left],[right]);require(new['passed'],'Legitimate cancelling Adam moment accepted')
        for sign in (-1,1):
            corrupt=first_moment_error(np,[actual+sign*1e-7],np.array([expected]),[left],[right])
            require(not corrupt['passed'],'Meaningful moment corruption still rejected');bad_rejected+=1
        rows.append(dict(first_gradient=first,previous_moment=m0,second_gradient=g,actual=actual,expected=expected,old_relative_error=old_error,old_rejects=old_reject,new_check=new))
    require(rejects==2,'Reproduce the two observed false rejections')
    with tempfile.TemporaryDirectory(prefix='E32_cancel_chain_',dir=a.out) as d:
        root=Path(d).resolve();require(root.is_relative_to(a.out.resolve()),'Contained synthetic fixture cleanup')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(321032)
            head=torch.nn.Module();head.add_module('layers',torch.nn.Sequential(torch.nn.Linear(512,64),torch.nn.SiLU(),torch.nn.Linear(64,24)))
        o=p['optimizer'];opt=torch.optim.Adam(head.parameters(),lr=o['learning_rate'],betas=tuple(o['betas']),eps=o['eps'],weight_decay=0,foreach=False)
        shim=SimpleNamespace(torch=torch,e=SimpleNamespace(residual=head,_unchanged_parents=lambda:None),optimizer=opt,p=p,root=root,check=lambda:None)
        snaps=[RealPorts.snapshot(shim,0)];traces=[]
        for step in range(1,33):
            if step==1:grads=[torch.full_like(v,.01) for v in head.parameters()]
            elif step==2:grads=[(-9*opt.state[v]['exp_avg']).clone() for v in head.parameters()]
            else:grads=[torch.sin(torch.arange(v.numel(),dtype=torch.float32).reshape(v.shape)*.003+step*.17+i)*.01 for i,v in enumerate(head.parameters())]
            f=root/('gradient_step_'+str(step)+'.pt')
            with f.open('xb') as stream:torch.save(dict(step=step,gradients=grads),stream)
            traces.append(dict(step=step,binding=file_binding(f)))
            RealPorts.update(shim,dict(gradients=grads,gradient_L2=float(torch.sqrt(sum(torch.sum(g*g) for g in grads)))),lambda:None)
            snaps.append(RealPorts.snapshot(shim,step))
        pp=dict(p,initial_head_sha256=snaps[0]['head_sha256'])
        w=dict(origin='synthetic_fixture',failure=None,fields=166432,AD_attempts=32,AD_completed=32,updates=32,pending_AD=None,pending_update=None,snapshots=snaps,gradient_traces=traces,ES_label_payload_reads=36)
        bounded_json(root/'E8_replay_v1.json',dict(status='EXACT_E8_HEAD_REPLAY_PASS',old_binding=pp['E8_binding'],new_snapshot=snaps[8],fixture_only=True))
        old_failure=None
        try:original_reader(pp,root,w,lambda:None)
        except ValueError as exc:old_failure=str(exc)
        require(old_failure=='Independent E32 Adam moment/finite-delta readback','Original reader rejects this otherwise valid captured chain')
        result=audit_saved(pp,root,w,lambda:None)
        require(result['status']=='SYNTHETIC_ROUNDOFF_READBACK_TEST_ONLY' and result['independent_block_steps']==128,'New reader accepts same frozen synthetic chain')
    require(not torch.cuda.is_initialized(),'No GPU initialization')
    receipt=dict(status='NEW_MOMENT_CANCELLATION_COUNTEREXAMPLES_AND_FULL_READER_REGRESSION_PASS',scalar_cases=rows,
        original_false_rejections=rejects,corruption_cases_rejected=bad_rejected,original_full_chain_rejection=old_failure,
        new_reader_independent_block_steps=result['independent_block_steps'],new_reader_unchanged_gate_max_relative_error=result['maximum_unchanged_gate_relative_error'],
        synthetic_scalar_Adam_updates=6,synthetic_full_shape_tensor_updates=32,synthetic_optimizer_instances=4,
        real_model_fields=0,real_training_updates=0,AD=0,real_checkpoint_or_label_payload_reads=0,CUDA_initialized=False,
        old_controller_or_interface_suites_rerun=0,CPU_seconds=time.monotonic()-start,
        bindings=[file_binding(ROOT/f) for f in C.FILES]+[file_binding(__file__)],queued_actions=[])
    bounded_json(a.out/'CPU_result_v2.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('status','original_false_rejections','corruption_cases_rejected','new_reader_independent_block_steps','CPU_seconds','real_training_updates')}))


if __name__=='__main__':main()
