"""One bounded C32 original-bridge DC/AC derivative diagnosis, zero updates.

Exactly32 old fixed original-training bridge forwards, never RK4 sampling.
No optimizer constructed. Output gradients and mapped parameter/JVP quantities
are distinct; no gradient-energy fraction is interpreted as quality evidence.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_c010_C32_zero_quality_v1 as Q
from utils.c010_es_owned_process import (bounded_json,file_binding,make_token,python_command,
    WindowsJob,await_release,supervise_stage,watchdog,Identity,output_sizes,require)
from utils.c010_ce_live_outputs import LiveResourceGuard

TRAIN=Q.BASE
DEFAULT=ROOT/'logs/c010_C32_DC_AC_diagnostic_20261025/disabled_protocol_v1.json'
LIMITS=dict(owner_seconds=600,worker_seconds=540,watchdog_seconds=570,CPU_scoring_seconds=60,
    worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
    minimum_available_host_bytes=12<<30,minimum_free_GPU_bytes=9<<30,
    minimum_free_output_disk_bytes=1<<30,output_bytes=64<<20,log_bytes=8<<20)
read=Q.read;digest=Q.digest


def prepare():
    train=read(TRAIN/'enabled_protocol_v1.json');w=read(TRAIN/'actual_run/worker_result_v1.json')
    require(w['updates']==32 and w['parent_states_unchanged'] and w['observation_count']==64,'Completed C32 source')
    tasks=[t for t in train['tasks'] if t['kind']=='original_monitor' and t['step']==32]
    require([t['source_index'] for t in tasks]==list(range(4)) and all(len(t['seeds'])==8 for t in tasks),'Fixed32 original bridge draws')
    qp=Q.load(Q.ROOT/'logs/c010_C32_quality_real_20261025T044640Z/enabled_protocol_v1.json');Q.source_checks(qp)
    sources={b['path']:b for b in train['source_bindings']+qp['source_bindings']}
    sources[str(Path(__file__).resolve())]=file_binding(__file__)
    p=dict(schema='c010_C32_DC_AC_diagnostic_protocol_v1',status='IMPLEMENTED_DISABLED_ZERO_UPDATE_DIAGNOSTIC',
        protocol_file=str(DEFAULT),execution_enabled=False,execution_ready=False,limits=LIMITS,
        fields=32,AD_request_cap=448,updates=0,endpoint_update=32,tasks=tasks,
        training_sources=train['training_sources'],original_candidate_binding=train['original_candidate_binding'],
        parent=train['parent'],parent_loader_source_bindings=train['parent_loader_source_bindings'],
        head31=w['snapshots'][31],head32=w['snapshots'][32],observations=w['observations_binding'],
        worker_binding=file_binding(TRAIN/'actual_run/worker_result_v1.json'),
        training_protocol_binding=file_binding(TRAIN/'enabled_protocol_v1.json'),
        original_terms=train['original_terms'],source_bindings=list(sources.values()),
        projection='unweighted temporal mean across all34 frames per24 arm coordinates; AC complement, known-prefix mask reported separately',
        projection_dimensions=dict(DC=24,AC=33*24),dimension_adjustment='sqrt(33*DC_energy/AC_energy); fractions alone do not establish preference',
        parameter_probe='current source8-draw mean negative full head gradient / L2; local JVP only, no step',
        past_update_probe='normalized actual theta32-theta31 at theta32; not a replay or proposed update',
        AD_accounting='maximum384 autograd.grad requests plus64 autograd.functional.jvp requests; internal reverse sweeps not separately counted',
        label_scope='original four opened training sources only; existing join reads their own endpoint labels for equality; no development/sealed labels',
        quality_evaluated=False,parameter_updates_permitted=False,automatic_retry=False,automatic_extension=False,queued_actions=[])
    DEFAULT.parent.mkdir(exist_ok=False);bounded_json(DEFAULT,p);sources_check(load())
    print(json.dumps(dict(status=p['status'],fields=32,AD_request_cap=448,updates=0)))


def load(path=None):
    path=DEFAULT if path is None else Path(path);p=read(path)
    require(p['schema']=='c010_C32_DC_AC_diagnostic_protocol_v1' and p['protocol_file']==str(path.resolve()),'Explicit new diagnostic protocol')
    require(p['limits']==LIMITS and (p['fields'],p['AD_request_cap'],p['updates'],p['endpoint_update'])==(32,448,0,32),'Fixed diagnostic budget')
    require(type(p['execution_enabled']) is type(p['execution_ready']) is bool and p['parameter_updates_permitted'] is False,'Typed zero-update flags')
    for b in (p['worker_binding'],p['training_protocol_binding']):require(file_binding(b['path'])==b,'Original C32 metadata unchanged')
    w=read(p['worker_binding']['path']);t=read(p['training_protocol_binding']['path'])
    require(p['head31']==w['snapshots'][31] and p['head32']==w['snapshots'][32] and p['observations']==w['observations_binding'],'Exact saved head and bridge')
    require(p['tasks']==[x for x in t['tasks'] if x['kind']=='original_monitor' and x['step']==32]
            and p['training_sources']==t['training_sources'] and p['original_candidate_binding']==t['original_candidate_binding']
            and p['parent']==t['parent'] and p['original_terms']==t['original_terms']
            and p['parent_loader_source_bindings']==t['parent_loader_source_bindings'],'Unchanged original support/math')
    return p


def sources_check(p):
    require(p==load(p['protocol_file']),'Exact diagnostic plan')
    for b in p['source_bindings']+[p['head31']['binding'],p['head32']['binding'],p['observations'],p['original_candidate_binding']]:
        require(file_binding(b['path'])==b,'Frozen diagnostic source/input changed')


def admit(p,b):
    require(p['execution_enabled'] is p['execution_ready'] is True,'Diagnostic disabled before authorization/token/model')
    require(type(b) is dict and b['bytes']<=65536 and file_binding(b['path'])==b,'Separate zero-update scope')
    a=read(b['path'])
    require(a['schema']=='c010_C32_DC_AC_start_v1' and a['source']=='direct_user_message'
        and a['intent']=='one_C32_DC_AC_derivative_diagnostic' and a['protocol_sha256']==digest(p)
        and bool(a['user_instruction']) and a['fields']==32 and a['AD_request_cap']==448 and a['updates']==0
        and a['limits']==LIMITS and a['allow_retry'] is a['allow_extension'] is False,'Single bound diagnostic only')


def stage(p,path,sha,kind):
    token=await_release(path,sha,kind);admit(p,token['launch_admission']);sources_check(p)
    require(token['protocol_sha256']==digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==LIMITS,'Exact owned diagnostic')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=LiveResourceGuard(token,job)
    last=[-math.inf];start=time.monotonic()
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Diagnostic absolute deadline/STOP')
        if kind=='scorer':require(now-start<LIMITS['CPU_scoring_seconds'],'CPU readback stage bound')
        if now-last[0]>=.25:guard.sample();last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated()<=LIMITS['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=LIMITS['GPU_reserved_bytes'],'GPU peaks')
    try:
        if kind=='worker':worker(p,token,root,check)
        else:audit(p,token,root,check)
    finally:job.close()


def worker(p,token,root,check):
    state=dict(schema='c010_C32_DC_AC_worker_v1',protocol_sha256=digest(p),attempt_nonce=token['nonce'],
        fields=0,AD_requests=0,VJP_requests=0,JVP_requests=0,updates=0,optimizer_instances=0,source_results=[],
        original_join_completed=False,old_bridge_reproduced=False,head_parents_unchanged=False,failure=None)
    e=None;hooks=[];arrays={};torch=None
    try:
        import psutil
        require(psutil.virtual_memory().available>=LIMITS['minimum_available_host_bytes'],'Diagnostic host RAM floor')
        require(psutil.disk_usage(str(root)).free>=LIMITS['minimum_free_output_disk_bytes'],'Diagnostic disk floor')
        import torch
        import numpy as np
        require(torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=LIMITS['minimum_free_GPU_bytes'],'Diagnostic GPU floor')
        torch.cuda.reset_peak_memory_stats()
        from utils.c010_es_bound_inputs import load_original_parents,checked_bytes
        from utils.c010_original_source_adapter import load_joined_training
        from utils.c010_original_objective_control import OriginalArmField,build_control_graph
        from utils.c010_arm_zero_update_pipeline import _tree_hash
        from assets.measure_c010_e095_fixed_risk_v1 import model_hash
        original=read(p['original_candidate_binding']['path'])
        require(original['training_source_metadata']==p['training_sources'],'Exact opened training sources')
        sources,join=load_joined_training(original,check_budget=check)
        bounded_json(root/'original_training_join_v1.json',join);state['original_join_completed']=True
        e=load_original_parents(dict(common=dict(parent=p['parent']),source_bindings=p['parent_loader_source_bindings']),check_budget=check)
        saved=torch.load(p['head32']['binding']['path'],map_location='cpu',weights_only=True)
        old=torch.load(p['head31']['binding']['path'],map_location='cpu',weights_only=True)
        require(saved['step']==32 and old['step']==31 and _tree_hash(saved['head'])==p['head32']['head_sha256']
                and _tree_hash(old['head'])==p['head31']['head_sha256'],'Exact saved C31/C32 tensor bytes')
        e.residual.load_state_dict(saved['head'],strict=True)
        params=tuple(e.residual.parameters());keys=tuple(e.residual.state_dict())
        fixed=tuple(q.detach() for q in params)
        delta=tuple((saved['head'][k]-old['head'][k]).to(e.device) for k in keys)
        delta_norm=torch.sqrt(sum(x.double().square().sum() for x in delta))
        require(float(delta_norm)>0,'Observed nonzero last update')
        past=tuple((d/delta_norm).to(torch.float32) for d in delta)
        for i,k in enumerate(keys):arrays['head_'+str(i)]=saved['head'][k].numpy().copy()
        del saved,old
        obs=np.load(p['observations']['path'],allow_pickle=False);baseline=read(p['worker_binding']['path'])
        def count(module,args):
            check();require(state['fields']<32,'32 exact bridge fields, no warmup');state['fields']+=1
        hooks=[m.register_forward_pre_hook(count) for m in (e.reference,e.candidate)]
        captured=[]
        def capture(module,args,out):captured.append((args[0].detach(),out))
        hooks.append(e.residual.register_forward_hook(capture))
        def grad(loss,targets,**kwargs):
            check();require(state['AD_requests']<448,'AD request cap');state['AD_requests']+=1;state['VJP_requests']+=1
            return torch.autograd.grad(loss,targets,**kwargs)
        def jvp(hidden,direction):
            check();require(state['AD_requests']<448,'AD request cap');state['AD_requests']+=1;state['JVP_requests']+=1
            def function(w1,b1,w2,b2):return torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(hidden,w1,b1)),w2,b2)
            with torch.enable_grad():value,tangent=torch.autograd.functional.jvp(function,fixed,direction,create_graph=False,strict=True)
            return value.detach(),tangent.detach()
        for task in p['tasks']:
            source=task['source_index'];field=OriginalArmField(e,origin='prospective_control')
            cases=[];totals=[];head_dc=[];head_ac=[];logs=[]
            for draw,seed in enumerate(task['seeds']):
                check();captured.clear();features,motion,sem,stats=sources[source].original_arguments(draw//2,device=e.device)
                graph=build_control_graph(field,features,motion,sem,stats,seed=seed,deadline=token['worker_deadline'],cancelled=lambda:(root/'STOP').exists())
                require(len(captured)==1 and set(graph.terms)==set(p['original_terms']),'One actual head and exact nine original terms')
                hidden,out=captured[0];prefix=f'r{source}_d{draw}'
                require(np.array_equal(hidden.cpu().numpy(),obs['s32_'+prefix+'_hidden'])
                        and np.array_equal(out.detach().cpu().numpy(),obs['s32_'+prefix+'_residual']),'Exact archived C32 bridge replay')
                gout,*gp=grad(graph.scalar,(out,*params),retain_graph=True,allow_unused=False)
                dc=gout.mean(dim=1,keepdim=True).expand_as(gout);ac=gout-dc
                a=grad(out,params,grad_outputs=dc,retain_graph=True,allow_unused=False)
                b=grad(out,params,grad_outputs=ac,retain_graph=True,allow_unused=False)
                error=max(float((x-y-z).abs().max()) for x,y,z in zip(gp,a,b))
                require(error<2e-5,'Mapped gradient additivity')
                term_rows={};term_grads={}
                for name in p['original_terms']:
                    term=graph.terms[name]
                    if term.requires_grad:
                        g,=grad(term,(out,),retain_graph=True,allow_unused=True)
                        connected=g is not None
                    else:g=None;connected=False
                    g=torch.zeros_like(out) if g is None else g.detach()
                    require(torch.isfinite(g).all(),'Finite original term derivative')
                    term_grads[name]=g
                    gd=g.mean(dim=1,keepdim=True).expand_as(g);ga=g-gd
                    term_rows[name]=dict(weighted_loss_value=float(term.detach()),output_connected=connected,
                        DC_squared_L2=float(gd.double().square().sum()),AC_squared_L2=float(ga.double().square().sum()))
                    arrays[prefix+'_term_'+name]=g.cpu().numpy().copy()
                residual=(sum(term_grads.values())-gout).double()
                require(float(residual.abs().max())<2e-5,'Nine output gradients sum to full total')
                arrays[prefix+'_hidden']=hidden.cpu().numpy().copy();arrays[prefix+'_residual']=out.detach().cpu().numpy().copy()
                arrays[prefix+'_gout']=gout.detach().cpu().numpy().copy()
                logs.append(graph.logs)
                totals.append(tuple(x.detach() for x in gp));head_dc.append(tuple(x.detach() for x in a));head_ac.append(tuple(x.detach() for x in b))
                cases.append(dict(prefix=prefix,draw=draw,seed=seed,known_prefix_frames=graph.receipt['known_prefix_frames'],
                    terms=term_rows,output_DC_squared_L2=float(dc.double().square().sum()),output_AC_squared_L2=float(ac.double().square().sum()),
                    parameter_additivity_max_abs_error=error,term_sum_max_abs_error=float(residual.abs().max())))
                del graph,gout,dc,ac,gp,a,b,term_grads;captured.clear()
            average=lambda values:tuple(torch.stack([v[k] for v in values]).mean(dim=0) for k in range(4))
            g=average(totals);gdc=average(head_dc);gac=average(head_ac)
            norm=torch.sqrt(sum(x.double().square().sum() for x in g));require(float(norm)>0,'Nonzero current source-mean full head gradient')
            negative=tuple((-x/norm).to(torch.float32) for x in g)
            for k in range(4):
                arrays[f'source{source}_parameter_total_{k}']=g[k].cpu().numpy().copy()
                arrays[f'source{source}_parameter_DC_{k}']=gdc[k].cpu().numpy().copy()
                arrays[f'source{source}_parameter_AC_{k}']=gac[k].cpu().numpy().copy()
                arrays[f'source{source}_negative_gradient_{k}']=negative[k].cpu().numpy().copy()
            for case in cases:
                prefix=case['prefix'];hidden=torch.from_numpy(arrays[prefix+'_hidden']).to(e.device)
                go=torch.from_numpy(arrays[prefix+'_gout']).to(e.device);gd=go.mean(dim=1,keepdim=True).expand_as(go);ga=go-gd
                directions={}
                for name,direction in (('negative_source_gradient',negative),('past_31_32_direction',past)):
                    value,tangent=jvp(hidden,direction)
                    require(torch.allclose(value,torch.from_numpy(arrays[prefix+'_residual']).to(e.device),rtol=1e-6,atol=1e-8),'Functional head matches actual bridge')
                    arrays[prefix+'_JVP_'+name]=tangent.cpu().numpy().copy()
                    directions[name]=dict(DC_derivative=float((gd.double()*tangent.double()).sum()),
                        AC_derivative=float((ga.double()*tangent.double()).sum()),
                        total_derivative=float((go.double()*tangent.double()).sum()),
                        response_DC_energy=float(tangent.mean(dim=1,keepdim=True).double().square().mean()),
                        response_total_energy=float(tangent.double().square().mean()),
                        term_derivatives={key:float((torch.from_numpy(arrays[prefix+'_term_'+key]).to(e.device).double()*tangent.double()).sum()) for key in p['original_terms']})
                case['directions']=directions
            monitor=next(x for x in baseline['monitors'] if x['step']==32 and x['source_index']==source)
            values={k:sum(x[k] for x in logs)/8 for k in logs[0]}
            require(values==monitor['values'],'Exact full original C32 monitor values')
            measured=sum(c['directions']['negative_source_gradient']['total_derivative'] for c in cases)/8
            require(abs(measured+float(norm))<1e-4+1e-5*float(norm),'Parameter/output chain rule for current source-mean steepest descent')
            state['source_results'].append(dict(source_index=source,cases=cases,original_values=values,
                total_parameter_gradient_L2=float(norm),DC_parameter_gradient_L2=float(torch.sqrt(sum(x.double().square().sum() for x in gdc))),
                AC_parameter_gradient_L2=float(torch.sqrt(sum(x.double().square().sum() for x in gac))),
                parameter_DC_AC_dot=float(sum((a.double()*b.double()).sum() for a,b in zip(gdc,gac))),
                steepest_descent_chain_error=abs(measured+float(norm))))
            bounded_json(root/f'source{source}_result_v1.json',state['source_results'][-1]);del totals,head_dc,head_ac
        for k in range(4):arrays[f'past_direction_{k}']=past[k].cpu().numpy().copy()
        obs.close()
        state['old_bridge_reproduced']=True
        state['head_parents_unchanged']=_tree_hash(dict(e.residual.state_dict()))==p['head32']['head_sha256'] and model_hash(e.reference)==model_hash(e.candidate)==p['parent']['expected_model_state_sha256_from_archive']
        require(state['head_parents_unchanged'] and state['fields']==32 and state['JVP_requests']==64
                and state['AD_requests']==state['VJP_requests']+state['JVP_requests']<=448
                and all(q.grad is None for m in (e.reference,e.candidate,e.residual) for q in m.parameters()),'Zero update unchanged state, exact complete support')
        with (root/'diagnostic_arrays_v1.npz').open('xb') as f:np.savez_compressed(f,**arrays)
        state['arrays_binding']=file_binding(root/'diagnostic_arrays_v1.npz');check()
    except BaseException as exc:state['failure']=dict(type=type(exc).__name__,message=str(exc));raise
    finally:
        for hook in hooks:hook.remove()
        state.update(elapsed_from_owner=time.monotonic()-token['start'],
            peak_GPU_allocated_bytes=0 if torch is None or not torch.cuda.is_initialized() else torch.cuda.max_memory_allocated(),
            peak_GPU_reserved_bytes=0 if torch is None or not torch.cuda.is_initialized() else torch.cuda.max_memory_reserved(),
            quality_evaluated=False,queued_actions=[])
        bounded_json(root/'worker_result_v1.json',state)


def analytic_jvp(np,x,params,direction):
    w1,b1,w2,b2=params;dw1,db1,dw2,db2=direction
    h=x@w1.T+b1;s=1/(1+np.exp(-h));a=h*s
    dh=x@dw1.T+db1;da=dh*s*(1+h*(1-s))
    return da@w2.T+a@dw2.T+db2


def audit(p,token,root,check):
    import os
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    import numpy as np
    w=read(root/'worker_result_v1.json')
    require(w['failure'] is None and w['protocol_sha256']==digest(p) and w['attempt_nonce']==token['nonce']
            and w['fields']==32 and w['updates']==w['optimizer_instances']==0
            and w['old_bridge_reproduced'] and w['head_parents_unchanged'],'Completed actual diagnosis')
    require(file_binding(w['arrays_binding']['path'])==w['arrays_binding'] and w['arrays_binding']['bytes']<32<<20,'Bound diagnostic arrays')
    sources=[];errors=[];checks=0
    with np.load(w['arrays_binding']['path'],allow_pickle=False) as z:
        head=[z['head_'+str(k)].astype(np.float64) for k in range(4)]
        past=[z['past_direction_'+str(k)].astype(np.float64) for k in range(4)]
        for row in w['source_results']:
            check();i=row['source_index'];directions={}
            total=[z[f'source{i}_parameter_total_{k}'].astype(np.float64) for k in range(4)]
            mapped_dc=[z[f'source{i}_parameter_DC_{k}'].astype(np.float64) for k in range(4)]
            mapped_ac=[z[f'source{i}_parameter_AC_{k}'].astype(np.float64) for k in range(4)]
            norm=math.sqrt(sum(float(np.sum(v*v)) for v in total))
            require(abs(norm-row['total_parameter_gradient_L2'])<1e-7+1e-7*norm,'Independent parameter gradient norm')
            for a,b,c in zip(total,mapped_dc,mapped_ac):require(np.allclose(a,b+c,rtol=1e-4,atol=2e-5),'Independent mapped additivity')
            full=dc=ac=0.;terms={key:[0.,0.] for key in p['original_terms']}
            for case in row['cases']:
                prefix=case['prefix'];g=z[prefix+'_gout'].astype(np.float64);gd=g.mean(axis=1,keepdims=True);ga=g-gd
                dc+=float(np.sum(np.broadcast_to(gd,g.shape)**2));ac+=float(np.sum(ga**2));full+=float(np.sum(g**2))
                require(abs(dc+ac-full)<1e-7+1e-6*full,'Orthogonal output-gradient energy')
                for key in terms:
                    a=z[prefix+'_term_'+key].astype(np.float64);b=a.mean(axis=1,keepdims=True)
                    terms[key][0]+=float(np.sum(np.broadcast_to(b,a.shape)**2));terms[key][1]+=float(np.sum((a-b)**2))
                for name,direction in (('negative_source_gradient',[z[f'source{i}_negative_gradient_{k}'].astype(np.float64) for k in range(4)]),('past_31_32_direction',past)):
                    expected=analytic_jvp(np,z[prefix+'_hidden'].astype(np.float64),head,direction)
                    actual=z[prefix+'_JVP_'+name].astype(np.float64)
                    err=float(np.max(np.abs(expected-actual)));errors.append(err);checks+=1
                    require(np.allclose(expected,actual,rtol=2e-4,atol=2e-7),'Independent NumPy head directional derivative')
                    measured=case['directions'][name]
                    for key,value in (('total_derivative',np.sum(g*actual)),('DC_derivative',np.sum(gd*actual)),('AC_derivative',np.sum(ga*actual))):
                        require(abs(float(value)-measured[key])<1e-6+1e-6*abs(float(value)),'Saved signed derivative readback')
            for name in ('negative_source_gradient','past_31_32_direction'):
                values=[c['directions'][name] for c in row['cases']]
                result={k:float(np.mean([v[k] for v in values])) for k in ('total_derivative','DC_derivative','AC_derivative','response_DC_energy','response_total_energy')}
                result['response_DC_energy_fraction']=result['response_DC_energy']/result['response_total_energy']
                result['signed_DC_share_of_total_descent']=None if result['total_derivative']==0 else result['DC_derivative']/result['total_derivative']
                result['signed_AC_share_of_total_descent']=None if result['total_derivative']==0 else result['AC_derivative']/result['total_derivative']
                result['term_derivatives']={key:float(np.mean([v['term_derivatives'][key] for v in values])) for key in p['original_terms']}
                require(abs(sum(result['term_derivatives'].values())-result['total_derivative'])<1e-5+1e-5*abs(result['total_derivative']),'Nine signed contributions close')
                directions[name]=result
            sources.append(dict(source_index=i,output_gradient_DC_energy_fraction=dc/full,output_gradient_AC_energy_fraction=ac/full,
                DC_to_AC_per_degree_RMS=None if ac==0 else math.sqrt(33*dc/ac),
                output_gradient_squared_L2_mean=full/8,terms={key:dict(DC_energy_fraction=None if a+b==0 else a/(a+b),
                    DC_to_AC_per_degree_RMS=None if b==0 else math.sqrt(33*a/b),
                    squared_L2_mean=(a+b)/8) for key,(a,b) in terms.items()},
                parameter_gradient_L2=row['total_parameter_gradient_L2'],parameter_DC_L2=row['DC_parameter_gradient_L2'],
                parameter_AC_L2=row['AC_parameter_gradient_L2'],parameter_DC_AC_dot=row['parameter_DC_AC_dot'],directions=directions))
    require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'Independent CPU readback no model/framework')
    sources_check(p);check()
    bounded_json(root/'CPU_readback_v1.json',dict(schema='c010_C32_DC_AC_readback_v1',protocol_sha256=digest(p),attempt_nonce=token['nonce'],
        status='COMPLETE_ORIGINAL_BRIDGE_DERIVATIVE_DESCRIPTION_NOT_QUALITY',sources=sources,
        analytic_JVP_checks=checks,maximum_analytic_JVP_absolute_difference=max(errors),
        actual_worker_fields=w['fields'],actual_AD_requests=w['AD_requests'],actual_VJP_requests=w['VJP_requests'],actual_JVP_requests=w['JVP_requests'],
        original_bridge_draws_reproduced=32,updates=0,quality_evaluated=False,default_promotion=False,
        warning='DC/AC parameter gradients need not be orthogonal; signed descent shares can be negative or exceed1. Local normalized SGD/JVP is not Adam or a deployed quality direction.',
        worker_binding=file_binding(root/'worker_result_v1.json'),arrays_binding=w['arrays_binding'],queued_actions=[]))


def run(p,output,authorization):
    admit(p,authorization);sources_check(p)
    auth=Path(authorization['path']);bounded_json(auth.with_name(auth.name+'.used.json'),dict(protocol_sha256=digest(p),authorization=authorization,automatic_retry=False))
    root=Path(output).resolve();root.mkdir(exist_ok=False)
    token=make_token(root,dict(protocol_sha256=digest(p),limits=LIMITS));token.update(protocol_file=p['protocol_file'],launch_admission=authorization)
    path=root/'owner_token_v1.json';bounded_json(path,token);sha=file_binding(path)['sha256']
    def command(mode):return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    job=WindowsJob(token['job_name']);guard=LiveResourceGuard(token,job);watch=None;failure=None;cpu=[None]
    try:
        with (root/'watchdog_stdout.txt').open('x') as out,(root/'watchdog_stderr.txt').open('x') as err:
            watch=subprocess.Popen(command('watchdog'),cwd=ROOT,shell=False,stdin=subprocess.DEVNULL,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            prior=guard.sample
            def sample(kind='worker_deadline'):
                require(watch.poll() is None and time.monotonic()<token['worker_deadline'],'Original owner/watchdog deadline')
                if cpu[0] is not None:require(time.monotonic()-cpu[0]<60,'Owner CPU stage60seconds')
                return prior('worker_deadline')
            guard.sample=sample
            supervise_stage(command('worker'),'worker',token,path,job,cwd=ROOT,guard=guard)
            pinned=[file_binding(root/'worker_result_v1.json'),read(root/'worker_result_v1.json')['arrays_binding']]
            cpu[0]=time.monotonic();supervise_stage(command('scorer'),'scorer',token,path,job,cwd=ROOT,guard=guard)
            for b in pinned:require(file_binding(b['path'])==b,'Actual diagnostic changed during readback')
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if job.members():job.terminate()
        end=time.monotonic()+10
        while job.members() and time.monotonic()<end:time.sleep(.05)
        remaining=sorted(job.members());(root/'OWNER_FINISHED').touch(exist_ok=False)
        if watch is not None:
            try:watch.wait(timeout=3)
            except subprocess.TimeoutExpired:watch.kill();watch.wait(timeout=5);failure=failure or dict(type='Cleanup',message='Forced owned watchdog cleanup')
        job.close();bounded_json(root/'lifecycle_v1.json',dict(protocol_sha256=digest(p),attempt_nonce=token['nonce'],failure=failure,
            resources_closed=not remaining and watch is not None and watch.returncode==0,remaining_job_PIDs=remaining,
            owner_seconds=time.monotonic()-token['start'],peak_job_RSS_bytes=guard.peak_RSS,queued_actions=[]))
    require(failure is None and read(root/'lifecycle_v1.json')['resources_closed'],'Diagnostic stopped, no automatic retry')
    for mode in ('worker','scorer'):
        child=read(root/(mode+'_owner_receipt_v1.json'));require(child['failure'] is None and child['return_code']==0 and not Identity(**child['child']).alive(),'Exact stage exited')
    w=read(root/'worker_result_v1.json');r=read(root/'CPU_readback_v1.json');sources_check(p)
    require(r['protocol_sha256']==digest(p) and r['attempt_nonce']==token['nonce'] and r['analytic_JVP_checks']==64,'Complete exact CPU readback')
    complete=dict(schema='c010_C32_DC_AC_completion_v1',status='COMPLETE_ZERO_UPDATE_DC_AC_DIAGNOSTIC_NOT_QUALITY',
        protocol_sha256=digest(p),attempt_nonce=token['nonce'],actual_fields=w['fields'],actual_AD_requests=w['AD_requests'],
        actual_updates=0,resources_closed=True,owner_seconds=time.monotonic()-token['start'],default_promotion=False,queued_actions=[],
        bindings=[file_binding(root/n) for n in ('owner_token_v1.json','lifecycle_v1.json','worker_result_v1.json','CPU_readback_v1.json','diagnostic_arrays_v1.npz')])
    total,logs=output_sizes(root);reserve=len(json.dumps(complete,ensure_ascii=False,indent=2).encode('utf-8'))
    require(time.monotonic()<token['owner_deadline'] and total+reserve<=LIMITS['output_bytes'] and logs<=LIMITS['log_bytes'],'Final publication bounds')
    bounded_json(root/'completion_v1.json',complete);print(json.dumps(complete),flush=True)


def test(p):
    import numpy as np
    import torch
    torch.manual_seed(41025)
    x=torch.randn(1,7,5,dtype=torch.float64);params=(torch.randn(3,5,dtype=torch.float64),torch.randn(3,dtype=torch.float64),torch.randn(2,3,dtype=torch.float64),torch.randn(2,dtype=torch.float64))
    direction=tuple(torch.randn_like(v) for v in params)
    fn=lambda w1,b1,w2,b2:torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(x,w1,b1)),w2,b2)
    _,v=torch.autograd.functional.jvp(fn,params,direction,strict=True)
    a=analytic_jvp(np,x.numpy(),[v.numpy() for v in params],[v.numpy() for v in direction])
    require(np.max(np.abs(a-v.numpy()))<1e-12,'Analytic head JVP agrees with independent AD')
    g=torch.randn(1,7,2,dtype=torch.float64);dc=g.mean(dim=1,keepdim=True).expand_as(g);ac=g-dc
    require(abs(float((dc*ac).sum()))<1e-12,'DC/AC orthogonality')
    leaves=tuple(v.clone().requires_grad_() for v in params);y=fn(*leaves)
    full=torch.autograd.grad(y,leaves,grad_outputs=g,retain_graph=True)
    d=torch.autograd.grad(y,leaves,grad_outputs=dc,retain_graph=True);c=torch.autograd.grad(y,leaves,grad_outputs=ac)
    require(max(float((a-b-c).abs().max()) for a,b,c in zip(full,d,c))<1e-12,'Mapped DC/AC additive, not presumed orthogonal')
    try:admit(p,None)
    except ValueError:pass
    else:raise AssertionError('Disabled diagnostic admitted')
    bounded_json(DEFAULT.parent/'targeted_math_checks_v1.json',dict(status='FOUR_NEW_SYNTHETIC_MATH_CHECKS_PASS',
        tests=['analytic_JVP_vs_AD','orthogonal_output_projection','mapped_parameter_gradient_additivity','disabled_before_scope_access'],
        real_fields=0,real_updates=0,real_training_inputs_read=False,old_interface_suites_rerun=False))
    print(json.dumps(dict(status='FOUR_SYNTHETIC_CHECKS_PASS',real_fields=0,updates=0)))


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);g=q.add_mutually_exclusive_group(required=True)
    for name in ('prepare','test','run','worker','scorer','watchdog'):g.add_argument('--'+name,action='store_true')
    q.add_argument('--protocol',type=Path);q.add_argument('--out',type=Path);q.add_argument('--authorization',type=Path);q.add_argument('--token',type=Path);q.add_argument('--token-sha');a=q.parse_args()
    if a.prepare:prepare()
    else:
        p=load(a.protocol)
        if a.test:test(p)
        else:
            require(p['execution_enabled'] is p['execution_ready'] is True,'Diagnostic disabled before token/output/model')
            if a.run:run(p,a.out,None if a.authorization is None else file_binding(a.authorization))
            elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
            else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
