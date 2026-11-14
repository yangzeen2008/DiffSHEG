"""Source-derived real UniDiffuser heads and an explicit expression-stage tape.

No replacement model, artificial vector field or default inference modification.
The equal-grid path preserves each RK4 stage. The coarse gesture path explicitly
uses fine expression nodes, including a separately evaluated final endpoint.
"""
from pathlib import Path
import ast,copy
ROOT=Path(__file__).absolute().parents[1]
def require(value,message):
    if not value:raise RuntimeError(message)
def build_heads(model):
    path=ROOT/'models/transformer.py';tree=ast.parse(path.read_bytes())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='UniDiffuser')
    source=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_forward_impl')
    index=next(i for i,n in enumerate(source.body) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='ges_noise_t' for x in n.targets))
    fn=copy.deepcopy(source);fn.name='expression_stage_impl';fn.decorator_list=[];fn.body=fn.body[:index]
    fn.body+=ast.parse("return dict(expression_velocity=exp_noise_t,timesteps=timesteps,audio_emb=audio_emb,length=length,person_id=person_id,add_cond=add_cond,pe_type=pe_type,gesture_y=gesture_y,mode_flags=(self.opt.expression_only,self.opt.expCondition_gesture_only,self.opt.gesture_only))").body
    ges=ast.parse('def gesture_stage_impl(self,gesture,stage):\n    pass').body[0]
    ges.body=[]
    for name in ('timesteps','audio_emb','length','person_id','add_cond','pe_type','gesture_y'):ges.body+=ast.parse(f"{name}=stage['{name}']").body
    ges.body+=[copy.deepcopy(source.body[index])]+ast.parse('return ges_noise_t').body
    ns=dict(model._forward_impl.__func__.__globals__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn,ges],type_ignores=[])),str(path),'exec'),ns)
    def flags():return (model.opt.expression_only,model.opt.expCondition_gesture_only,model.opt.gesture_only)
    def restore(value):model.opt.expression_only,model.opt.expCondition_gesture_only,model.opt.gesture_only=value
    def expression(x,t,kwargs):
        saved=flags()
        try:return ns['expression_stage_impl'](model,x,t,**kwargs)
        finally:restore(saved)
    def gesture(x,stage):
        saved=flags()
        try:restore(stage['mode_flags']);return ns['gesture_stage_impl'](model,x,stage)
        finally:restore(saved)
    return expression,gesture
def reference_sampler(flow,torch,limit):
    """Actual source sampler; CPU audit limits its iteration count on the 50-grid."""
    import types,inspect
    path=ROOT/'models/flow_matching.py';tree=ast.parse(path.read_bytes());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FlowMatching')
    node=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='sample_with_inpaint'))
    if limit!=flow.sample_steps:
        assignment=next(n for n in node.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='iterator' for x in n.targets));assignment.value=ast.parse(f'range({limit})',mode='eval').body
    ns=dict(inspect.unwrap(flow.sample_with_inpaint.__func__).__globals__);exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(path),'exec'),ns)
    return types.MethodType(ns['sample_with_inpaint'],flow)
def expression_tape(model,flow,torch,initial,noise,condition,kwargs,fine_steps,grid_steps=50):
    require(flow.use_rk4 and flow.transition_blend==0 and flow.rotation_speed_limit_deg==0 and flow.rotation_smoothing_strength==0,'Bounded unmodified RK4 profile')
    require(0<fine_steps<=grid_steps and fine_steps%2==0,'Even finite expression span')
    expr,ges=build_heads(model);b=initial.shape[0];split=model.opt.split_pos;gt=condition['gt'];mask=condition['outpainting_mask']
    times=torch.linspace(1.,0.,grid_steps+1,device=initial.device);img=initial.clone();stages=[];nodes=[];ticks=[]
    def apply(x,t):return torch.where(mask,(1.-t)*gt+t*noise,x)
    def evaluate(x,t):
        tb=torch.full((b,),t,device=initial.device)*1000.;stage=expr(x,tb,kwargs)
        return torch.cat((torch.zeros_like(x[...,:split]),stage['expression_velocity']),dim=-1),stage
    for i in range(fine_steps):
        tc=times[i].item();tn=times[i+1].item();dt=tn-tc;tm=tc+.5*dt;img=apply(img,tc)
        k1,s1=evaluate(img,tc);k2,s2=evaluate(apply(img+.5*dt*k1,tm),tm);k3,s3=evaluate(apply(img+.5*dt*k2,tm),tm);k4,s4=evaluate(apply(img+dt*k3,tn),tn)
        stages.append((s1,s2,s3,s4));nodes.append(s1);ticks.append((tc,tm,tm,tn));img=img+(dt/6.)*(k1+2*k2+2*k3+k4)
    # A k4 stage is not the weighted RK4 endpoint. Evaluate the actual endpoint.
    endpoint=apply(img,times[fine_steps].item());unused,last=evaluate(endpoint,times[fine_steps].item());nodes.append(last)
    return dict(stages=stages,nodes=nodes,times=times,ticks=ticks,expression=img[...,split:],initial=initial,noise=noise,condition=condition,gesture=ges,fine_steps=fine_steps,grid_steps=grid_steps)
def gesture_from_tape(flow,torch,tape,stride):
    require(stride in (1,2),'Only equal or half gesture grid')
    img=tape['initial'].clone();split=flow.gesture_dim;gt=tape['condition']['gt'];mask=tape['condition']['outpainting_mask'];noise=tape['noise'];deltas=[]
    def apply(x,t):return torch.where(mask,(1.-t)*gt+t*noise,x)
    def velocity(x,stage):return torch.cat((tape['gesture'](x[...,:split],stage),torch.zeros_like(x[...,split:])),dim=-1)
    for i in range(0,tape['fine_steps'],stride):
        tc=tape['times'][i].item();tn=tape['times'][i+stride].item();dt=tn-tc
        if stride==1:stages=tape['stages'][i];ts=tape['ticks'][i]
        else:
            tm=tape['times'][i+1].item();stages=(tape['nodes'][i],tape['nodes'][i+1],tape['nodes'][i+1],tape['nodes'][i+2]);ts=(tc,tm,tm,tn);deltas.append(tm-(tc+tn)/2.)
        img=apply(img,ts[0]);k1=velocity(img,stages[0]);k2=velocity(apply(img+.5*dt*k1,ts[1]),stages[1]);k3=velocity(apply(img+.5*dt*k2,ts[2]),stages[2]);k4=velocity(apply(img+dt*k3,ts[3]),stages[3]);img=img+(dt/6.)*(k1+2*k2+2*k3+k4)
    output=torch.cat((img[...,:split],tape['expression']),dim=-1);output=torch.where(mask,gt,output)
    output=flow._blend_inpaint_release(output,gt,mask);output=flow._repair_axis_angle_output(output,mask)
    return output,dict(gesture_steps=tape['fine_steps']//stride,stride=stride,midpoint_time_rule='original stage states at stride1; fine-node midpoint snap at stride2',max_midpoint_snap_delta=max((abs(x) for x in deltas),default=0.))
