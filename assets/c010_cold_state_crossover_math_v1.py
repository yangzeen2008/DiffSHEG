"""Cold state crossover seams. Import is stdlib only; no numerical work."""
import ast
import copy
import inspect
import json
import math
from pathlib import Path
import types
from assets import c010_checkpoint_half_switch_math_v1 as H

TRACKS=H.TRACKS
NEW=('AA','AE','EA')
ALIASES=dict(EE='C00',AA='C11',AE='C10',EA='C01')
PAIRS=(('AE_vs_EE','EE','AE'),('EA_vs_EE','EE','EA'),('AA_vs_EE','EE','AA'),
       ('EA_vs_AE','AE','EA'),('AA_vs_AE','AE','AA'),('AA_vs_EA','EA','AA'))
require=H.require
clone=H.clone
compile_method=H.compile_method
facade=H.facade
quality_validator=H.quality_validator
bundle_method=clone(H.bundle_method,NEW=NEW)


def rewritten(fn,replacements,**namespace):
    source=inspect.getsource(fn)
    for old,new in replacements.items():
        require(source.count(old)==1,'Exact source seam: '+old)
        source=source.replace(old,new,1)
    ns=dict(fn.__globals__,**namespace)
    exec(compile(source,'<cold-state-'+fn.__name__+'>','exec'),ns)
    return ns[fn.__name__]


def generation_method():
    from utils import c010_auxiliary_bundle_real_backend_v1 as B
    f=facade();f.TRACKS=NEW
    return compile_method(B,'RealBackend','_generate',{
        '([], {})':'(copy.deepcopy(self.carry_receipts), copy.deepcopy(self.carry_captures))',
        "self.spec['parent'] if track == 'E9' else endpoints[track]":"self.plan['endpoints']['E']",
        "self.torch.load(str(read_bound(b)), map_location='cpu', mmap=True)":"dict(encoder=self.models['E'].encoder.state_dict())",
        "self.protocol['parent_model_sha256'] if track == 'E9' else b['model_sha256']":"self.plan['model_SHA']['E']",
        't.encoder.register_forward_pre_hook(field_hook)':'self.dispatch_hook(field_hook)',
        't.diffusion.sample_with_inpaint(t.encoder, (1, 34, 192), model_kwargs=kwargs, inpaint_dict=condition, progress=False, device=self.device)':
            'sample(self,t,track,case,wi,condition,kwargs)',
        'self.model_calls - before == 200':'self.model_calls - before == self.expected_calls',
        'self.generation_model_calls == 24000':'self.generation_model_calls == 32000',
    },dict(C=f,sample=sample))


def segmented_sampler(original):
    """Keep the full grid/loop/postprocessing AST; change only range/init/tail."""
    import textwrap
    node=ast.parse(textwrap.dedent(inspect.getsource(original))).body[0]
    before=copy.deepcopy(node)
    for name in ('initial','fixed_noise','start','end','finish'):
        node.args.kwonlyargs.append(ast.arg(arg=name));node.args.kw_defaults.append(None)
    substitutions={"torch.randn(*shape, device=device)":"initial.clone()",
                   "torch.randn_like(gt) if gt is not None else None":"fixed_noise",
                   "range(steps)":"range(start,end)"}
    counts={k:0 for k in substitutions}
    class Edit(ast.NodeTransformer):
        def visit(self,n):
            key=ast.unparse(n) if isinstance(n,ast.expr) else None
            if key in substitutions:
                counts[key]+=1
                return ast.copy_location(ast.parse(substitutions[key],mode='eval').body,n)
            return super().visit(n)
    node=Edit().visit(node)
    require(all(v==1 for v in counts.values()),'Exact sampler initializer/range seams')
    loop=next(i for i,n in enumerate(node.body) if isinstance(n,ast.For))
    require(ast.dump(node.body[loop])==ast.dump(before.body[loop]),'Original RK4 loop AST unchanged')
    tail=node.body[loop+1:]
    require(isinstance(tail[-1],ast.Return),'Original sampler return')
    node.body=node.body[:loop+1]+[ast.If(test=ast.Name(id='finish',ctx=ast.Load()),body=tail[:-1],orelse=[]),tail[-1]]
    ns=dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<original-RK4-segment>','exec'),ns)
    return ns[node.name]


def sample(b,t,track,case,wi,condition,kwargs):
    torch=b.torch
    def call(key):
        def field(*args,**kw):
            b.current_hook(None,());b.role.counts['new_generation_root_calls']+=1
            return b.models[key].encoder(*args,**kw)
        return field
    if wi:
        b.expected_calls=200
        return t.diffusion.sample_with_inpaint(call('E'),(1,34,192),model_kwargs=kwargs,
            inpaint_dict=condition,progress=False,device=b.device)
    # Exactly the original two draws, even when retrieving a cached branch.
    initial=torch.randn(1,34,192,device=b.device)
    fixed=torch.randn_like(condition['gt'])
    key=case['id']
    noise=(b.array_hash(initial),b.array_hash(fixed))
    if key not in b.cross_cache:
        require(track=='AA','One first track owns each shared prefix graph')
        require(not condition['outpainting_mask'].any(),'Only cold-window crossover')
        if b.segment is None:b.segment=segmented_sampler(type(t.diffusion).sample_with_inpaint)
        def seg(state,model,start,end,finish):
            return b.segment(t.diffusion,call(model),(1,34,192),kwargs,condition,False,b.device,
                initial=state,fixed_noise=fixed,start=start,end=end,finish=finish)
        r=seg(initial,'E',0,25,False);a=seg(initial,'A',0,25,False)
        states=dict(EE=r,AA=a,AE=torch.cat((r[:,:,:141],a[:,:,141:]),-1),
                    EA=torch.cat((a[:,:,:141],r[:,:,141:]),-1))
        state_hashes={k:b.array_hash(v) for k,v in states.items()}
        outputs={k:seg(v,'E',25,50,True).detach().clone() for k,v in states.items()}
        require(torch.equal(outputs['EE'][:,:,141:],outputs['EA'][:,:,141:])
            and torch.equal(outputs['AE'][:,:,141:],outputs['AA'][:,:,141:]),'Cold34 E negative controls')
        refs=b.reference_captures[key]
        controls={}
        for k in ('EE','AA'):
            old='EE' if k=='EE' else 'AE'
            with b.np.load(b.checked(refs[old]),allow_pickle=False) as z:ref=z['prediction'].copy()
            now=outputs[k][0,:30].cpu().numpy()
            require(now.dtype==ref.dtype and b.array_hash(now)==b.array_hash(ref[:30]),'Original first30 bytes '+old)
            controls[old]=b.array_hash(now)
        b.role.save('cross_controls/'+key+'.json',dict(case_id=key,aliases=ALIASES,
            boundary='after_completed_outer24',state_hashes=state_hashes,noise=list(noise),
            original_first30=controls,E_negative_controls=True,
            nodes=dict(R_prefix=100,A_prefix=100,four_R_suffixes=400),actual_calls=600,
            mixed_G_difference_norm=float(torch.linalg.vector_norm((a-r)[:,:,:141]).item()),
            mixed_E_difference_norm=float(torch.linalg.vector_norm((a-r)[:,:,141:]).item())))
        b.cross_cache[key]=dict(noise=noise,outputs=outputs,remaining=set(NEW))
        b.expected_calls=600
    else:b.expected_calls=0
    cached=b.cross_cache[key]
    require(cached['noise']==noise and track in cached['remaining'],'Shared graph noise/once-only branch identity')
    cached['remaining'].remove(track)
    value=cached['outputs'][track].clone()
    if not cached['remaining']:del b.cross_cache[key]
    return value


def full_controls(b,captures):
    require(not b.cross_cache,'Every shared branch consumed exactly once')
    for case in facade().cases():
        arrays={}
        for track in TRACKS:
            with b.np.load(b.checked(captures[case['id'],track]),allow_pickle=False) as z:
                arrays[track]=z['prediction'].copy()
        require(b.array_hash(arrays['EE'][:,141:])==b.array_hash(arrays['EA'][:,141:])
            and b.array_hash(arrays['AE'][:,141:])==b.array_hash(arrays['AA'][:,141:]),'Full60 E negative controls')


compare_all=rewritten(H.compare_all,{'==14450':'==17340'},PAIRINGS=PAIRS,PAIRS=PAIRS)


def decision(role):
    from assets.c010_current_complete_metrics_decision_once_v1 import adapted_consumer
    from assets import consume_c010_auxiliary_bundle_quality_v1 as Original
    from utils import c010_auxiliary_bundle_prepare_v1 as C
    Parent=adapted_consumer(role.out,role.out,lambda consumer:role.check())
    collect=compile_method(Original,'Consumer','collect',
        {"len(jobs_file['jobs']) == len(metrics_file['cases']) == 30":"len(jobs_file['jobs']) == len(metrics_file['cases']) == 40"},dict(C=facade()))
    class Consumer(Parent):pass
    Consumer.collect=collect
    consumer=Consumer(role.out);consumer.out.mkdir();error=None
    try:
        payload=consumer.collect();comparisons=compare_all(payload)
        indexed,_,_=quality_validator()(payload)
        values={track:[] for track in TRACKS}
        for case in C.cases():
            for track in TRACKS:
                metric=indexed[case['id'],track]
                v=math.fsum(metric['native173'][name] for name in role.plan['cold_metric_fields'])/3
                values[track].append(dict(case_id=case['id'],source=case['source_key'],seed=case['seed'],value=v))
        sources={}
        for start in C.STARTS:
            source='val_chain_%05d'%start
            means={k:math.fsum(x['value'] for x in rows if x['source']==source)/2 for k,rows in values.items()}
            sources[source]=dict(means=means,G=means['EA']-means['EE'],E=means['AE']-means['EE'],
                interaction=means['AA']-means['AE']-means['EA']+means['EE'],total=means['AA']-means['EE'])
        causal=dict(aliases=ALIASES,metric_fields=role.plan['cold_metric_fields'],values=values,sources=sources,
            H_G=all(x['G']>0 for x in sources.values()),scope='CONTROLLED_STATE_CARRIER_NOT_UPSTREAM_ORIGIN_OR_CAUSE_SHARE')
        consumer.write(consumer.out/'causal_contrasts.json',causal)
        result=dict(schema='c010_cold_state_carrier_full_six_pairs_v1',comparisons=comparisons,
            aliases=ALIASES,new_cost_coordinates=17340,new_core_coordinates=30,
            new_generation_calls=24000,carried_generation_calls=8000,new_risk_calls=0,
            state_reset_bridge_risk='NOT_APPLICABLE_NOT_A_POINTWISE_FIELD',
            standalone_calls_per_case=dict(EE=800,AA=800,AE=900,EA=900),
            naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED',independent_confirmation=False,
            default_promotion=False,automatic_training_extension=False,historical_host_RNG_flags='UNKNOWN_PRESERVED',
            decision='FULL_STATE_CARRIER_PANEL_COMPLETE_NOT_RECIPE_ADMISSION')
        consumer.write(consumer.out/'index.json',consumer.pack(result))
        require(consumer.unpack(consumer.read(consumer.out/'index.json'))==result,'All17340 costs and benefits lossless')
    except BaseException as exc:error=type(exc).__name__+': '+str(exc);raise
    finally:
        import time
        consumer.write(consumer.out/'consumer_status.json',dict(status='COMPLETE' if error is None else 'STOP',
            error=error,input_bytes=consumer.input_bytes,output_bytes=consumer.output_bytes,
            new_model_calls=0,new_measurements=0,elapsed_seconds=time.monotonic()-consumer.started),terminal=True)
