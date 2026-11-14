"""Roundoff-aware E32 CPU reader; original compute/update ports unchanged."""
from pathlib import Path
from utils.c010_es_owned_process import require,file_binding
from utils.c010_e32_real_ports_v1 import RealPorts,read_replay


def first_moment_error(np,actual,expected,weighted_previous,weighted_gradient):
    """Old relative term plus gamma16 times the arithmetic operand scales.

gamma16 covers FP32 coefficient conversion and multiply/add or lerp rounding.
This is a numerical readback allowance,not optimization/quality evidence or
a guarantee for every clipping kernel. All other v1 checks remain unchanged.
"""
    u=float(np.finfo(np.float32).eps)/2;gamma=16*u/(1-16*u)
    norm=lambda x:float(np.linalg.norm(np.asarray(x,dtype=np.float64).ravel()))
    error=norm(np.asarray(actual,dtype=np.float64)-expected)
    relative_allowance=float(np.sqrt(np.finfo(np.float32).eps))*norm(expected)
    rounding_allowance=gamma*(norm(weighted_previous)+norm(weighted_gradient))
    allowance=relative_allowance+rounding_allowance
    return dict(error_L2=error,relative_allowance=relative_allowance,rounding_allowance=rounding_allowance,
        allowed_L2=allowance,passed=bool(error<=allowance),gamma16=gamma)


def audit_saved(p,root,w,check):
    import numpy as np
    import torch
    from utils.c010_arm_zero_update_pipeline import _tree_hash
    require(not torch.cuda.is_initialized(),'CPU E32 v2 artifact reader only')
    root=Path(root).resolve();require(w['origin'] in ('prospective_learning','synthetic_fixture') and w['failure'] is None,'Explicit complete E32 artifact origin')
    require((w['fields'],w['AD_attempts'],w['AD_completed'],w['updates'])==(166432,32,32,32) and w['pending_AD'] is w['pending_update'] is None,'Complete actual counters')
    require(w.get('ES_label_payload_reads')==36,'Exactly32 update and4 endpoint-monitor label returns')
    require([s['step'] for s in w['snapshots']]==list(range(33)) and [t['step'] for t in w['gradient_traces']]==list(range(1,33)),'All33 snapshots and32 gradient traces')
    shapes=((64,512),(64,),(24,64),(24,));names=('layers.0.weight','layers.0.bias','layers.2.weight','layers.2.bias')
    def load(binding,filename):
        check();require(Path(binding['path']).resolve()==root/filename and file_binding(binding['path'])==binding,'Exact in-attempt E32 artifact')
        require(binding['bytes']<=2<<20,'Bounded E32 head/gradient tensor container')
        return torch.load(binding['path'],map_location='cpu',weights_only=True)
    prev=None;largest=0.;blocks=0;moment_rows=[]
    for s in w['snapshots']:
        step=s['step'];bundle=load(s['binding'],'head_Adam_step_'+str(step)+'.pt')
        require(bundle['step']==step and set(bundle['head'])==set(names) and _tree_hash(bundle['head'])==s['head_sha256'],'Exact saved E32 head content')
        opt=bundle['optimizer'];group=opt['param_groups']
        require(len(group)==1 and group[0]['params']==[0,1,2,3] and group[0]['lr']==p['optimizer']['learning_rate'] and tuple(group[0]['betas'])==tuple(p['optimizer']['betas']) and group[0]['eps']==p['optimizer']['eps'] and group[0]['weight_decay']==0 and group[0]['foreach'] is False,'Unchanged own E32 Adam configuration')
        for name,shape in zip(names,shapes):
            q=bundle['head'][name];require(q.dtype==torch.float32 and tuple(q.shape)==shape and torch.isfinite(q).all(),'Finite FP32 E32 head')
        if step==0:
            require(not opt['state'] and s['head_sha256']==p['initial_head_sha256'],'Shared initial head and empty Adam')
        else:
            require(set(opt['state'])=={0,1,2,3},'Every head block owns Adam state')
            trace=load(w['gradient_traces'][step-1]['binding'],'gradient_step_'+str(step)+'.pt')
            require(trace['step']==step and len(trace['gradients'])==4,'Own gradient step')
            for i,shape in enumerate(shapes):
                g=trace['gradients'][i];st=opt['state'][i]
                require(g.dtype==torch.float32 and tuple(g.shape)==shape and torch.isfinite(g).all() and float(st['step'])==step,'Finite gradient and absolute Adam step')
                for key in ('exp_avg','exp_avg_sq'):
                    q=st[key];require(q.dtype==torch.float32 and tuple(q.shape)==shape and torch.isfinite(q).all(),'Finite correctly shaped Adam moments')
                require((st['exp_avg_sq']>=0).all(),'Nonnegative Adam second moments')
            gs=[g.numpy().astype(np.float64) for g in trace['gradients']]
            norm=float(np.sqrt(sum(float(np.sum(g*g)) for g in gs)));scale=min(1.,.5/(norm+1e-6))
            b1,b2=p['optimizer']['betas'];lr=p['optimizer']['learning_rate'];eps=p['optimizer']['eps']
            for i,name in enumerate(names):
                g=gs[i]*scale;oldstate={} if step==1 else prev['optimizer']['state'][i]
                m0=np.zeros_like(g) if step==1 else oldstate['exp_avg'].numpy().astype(np.float64)
                v0=np.zeros_like(g) if step==1 else oldstate['exp_avg_sq'].numpy().astype(np.float64)
                left=b1*m0;right=(1-b1)*g;m=left+right;v=b2*v0+(1-b2)*g*g
                old=prev['head'][name].numpy().astype(np.float64)
                expected=(old-lr*(m/(1-b1**step))/(np.sqrt(v/(1-b2**step))+eps)).astype(np.float32).astype(np.float64)-old
                actual=bundle['head'][name].numpy().astype(np.float64)-old
                first=first_moment_error(np,opt['state'][i]['exp_avg'].numpy(),m,left,right)
                require(first['passed'],'Roundoff-aware independent E32 first-moment readback')
                moment_rows.append(dict(step=step,block=name,**first))
                # Second-moment and parameter-delta gates remain exactly v1.
                for a,b in [(opt['state'][i]['exp_avg_sq'].numpy(),v),(actual,expected)]:
                    error=float(np.linalg.norm((a-b).ravel())/max(float(np.linalg.norm(b.ravel())),1e-20));largest=max(largest,error)
                    require(error<=float(np.sqrt(np.finfo(np.float32).eps)),'Independent E32 Adam second-moment/finite-delta readback')
                blocks+=1
        prev=bundle
    replay=read_replay(root/'E8_replay_v1.json');require(replay['status']=='EXACT_E8_HEAD_REPLAY_PASS' and replay['old_binding']==p['E8_binding'] and replay['new_snapshot']==w['snapshots'][8],'Bound exact E8 replay receipt')
    require(not torch.cuda.is_initialized(),'No CUDA readback')
    return dict(status='SYNTHETIC_ROUNDOFF_READBACK_TEST_ONLY' if w['origin']=='synthetic_fixture' else 'E32_ROUNDOFF_AWARE_ADAM_READBACK_PASS_NOT_QUALITY',
        readback_version=2,origin=w['origin'],snapshots=33,gradient_traces=32,independent_block_steps=blocks,
        maximum_unchanged_gate_relative_error=largest,first_moment_checks=moment_rows,
        quality_evaluated=False,new_parent_fields=0,updates=0)
