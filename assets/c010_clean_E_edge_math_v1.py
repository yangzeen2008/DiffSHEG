"""Stage-bound clean-E edge forcing; stdlib-only at import, no public run."""
import copy
import math
from assets import c010_checkpoint_half_switch_math_v1 as H
from assets import c010_cold_state_crossover_math_v1 as C
from assets.c010_cold_state_crossover_sampler_fix_v2 import segmented_sampler

TRACKS=H.TRACKS
NEW=('AE','EA')
ALIASES=dict(EE='B00',AE='B10',EA='B01',AA='B11')
NEW_PAIRS=(('AE_vs_EE','EE','AE'),('EA_vs_EE','EE','EA'),('EA_vs_AE','AE','EA'),
           ('AA_vs_AE','AE','AA'),('AA_vs_EA','EA','AA'))
PAIRS=NEW_PAIRS+(('AA_vs_EE','EE','AA'),)
require=H.require
clone=H.clone
rewritten=C.rewritten
compile_method=H.compile_method
facade=H.facade
quality_validator=H.quality_validator
bundle_method=H.bundle_method
compare_new=clone(H.compare_all,PAIRS=NEW_PAIRS)


def generation_method():
    from utils import c010_auxiliary_bundle_real_backend_v1 as B
    f=facade();f.TRACKS=NEW
    return compile_method(B,'RealBackend','_generate',{
        '([], {})':'(copy.deepcopy(self.carry_receipts),copy.deepcopy(self.carry_captures))',
        "self.spec['parent'] if track == 'E9' else endpoints[track]":"self.plan['endpoints']['E']",
        "self.torch.load(str(read_bound(b)), map_location='cpu', mmap=True)":"dict(encoder=self.models['E'].encoder.state_dict())",
        "self.protocol['parent_model_sha256'] if track == 'E9' else b['model_sha256']":"self.plan['model_SHA']['E']",
        't.encoder.register_forward_pre_hook(field_hook)':'self.dispatch_hook(field_hook)',
        't.diffusion.sample_with_inpaint(t.encoder, (1, 34, 192), model_kwargs=kwargs, inpaint_dict=condition, progress=False, device=self.device)':
            'sample(self,t,track,case,wi,condition,kwargs)',
        'self.model_calls - before == 200':'self.model_calls - before == self.expected_calls',
        'self.generation_model_calls == 24000':'self.generation_model_calls == 22000',
    },dict(C=f,sample=sample))


class StageEdge:
    """One original prefix; exactly one actual G port per full root forward."""
    def __init__(self,b,key,traces,donor=None):
        self.b=b;self.key=key;self.traces=traces;self.donor=donor;self.calls=0;self.rows=[]

    def __call__(self,x,**kw):
        b=self.b;torch=b.torch;i=self.calls
        require(i<100,'Exactly100 ordered prefix stages')
        time_hash=b.array_hash(kw['timesteps'])
        e=x[:,:,141:].detach().clone();captured=[]
        if self.donor is not None:
            require(time_hash==self.traces['E'][i]['time']==self.traces[self.donor][i]['time'],
                    'Original stage/time, including distinct k2/k3')
            require(torch.equal(e,self.traces['E'][i]['e']),'Recipient stage E equals actual reference E')
        def port(module,args):
            require(len(args)>=3 and len(captured)==0,'Exactly one positional original G entry')
            audio=args[2];before=b.array_hash(audio[:,:,:-51]);m=audio[:,:,-51:].detach().clone()
            require(tuple(m.shape)==(1,34,51) and bool(torch.isfinite(m).all()),'Finite actual mediator shape')
            if self.donor is None:
                captured.append(dict(m=m,audio=before));return None
            wanted=self.traces[self.donor][i]['m']
            replacement=torch.cat((audio[:,:,:-51],wanted),-1)
            require(before==self.traces[self.key][i]['audio']==b.array_hash(replacement[:,:,:-51]),
                    'Recipient learned audio unchanged and matches its own natural endpoint')
            require(torch.equal(replacement[:,:,-51:],wanted),'Exact donor tensor at actual G input')
            captured.append(dict(audio=before,m_hash=b.array_hash(wanted),E_hash=b.array_hash(e),time=time_hash))
            return args[:2]+(replacement,)+args[3:]
        handle=b.models[self.key].encoder.encoder_ges.register_forward_pre_hook(port)
        try:
            b.current_hook(None,());b.role.counts['new_generation_root_calls']+=1
            out=b.models[self.key].encoder(x,**kw)
        finally:handle.remove()
        require(len(captured)==1,'One actual mediator port witnessed')
        if self.donor is None:
            self.traces[self.key].append(dict(e=e,v=out[:,:,141:].detach().clone(),m=captured[0]['m'],
                audio=captured[0]['audio'],time=time_hash))
        else:
            self.rows.append(captured[0])
            out=torch.cat((out[:,:,:141],self.traces['E'][i]['v']),-1)
        self.calls+=1
        return out

    def complete(self):require(self.calls==100,'Complete100 original RK4 prefix stages')


def sample(b,t,track,case,wi,condition,kwargs):
    torch=b.torch
    def plain(key):
        def call(*args,**kw):
            b.current_hook(None,());b.role.counts['new_generation_root_calls']+=1
            return b.models[key].encoder(*args,**kw)
        return call
    if wi:
        b.expected_calls=200
        return t.diffusion.sample_with_inpaint(plain('E'),(1,34,192),model_kwargs=kwargs,
            inpaint_dict=condition,progress=False,device=b.device)
    initial=torch.randn(1,34,192,device=b.device);fixed=torch.randn_like(condition['gt'])
    noise=(b.array_hash(initial),b.array_hash(fixed));key=case['id']
    if key not in b.edge_cache:
        require(track=='AE' and not bool(condition['outpainting_mask'].any()),'One cold graph, owned by first new track')
        if b.segment is None:b.segment=segmented_sampler(type(t.diffusion).sample_with_inpaint)
        def segment(state,field,start,end,finish):
            return b.segment(t.diffusion,field,(1,34,192),kwargs,condition,False,b.device,
                initial=state,fixed_noise=fixed,start=start,end=end,finish=finish)
        traces=dict(E=[],A=[]);natural={}
        for model in ('E','A'):
            field=StageEdge(b,model,traces)
            natural[model]=segment(initial,field,0,25,False);field.complete()
        payload=sum(v.numel()*v.element_size() for trace in traces.values() for row in trace for k,v in row.items() if k in ('e','v','m'))
        require(payload<=8<<20,'Frozen per-case trace payload8MiB')
        require(not all(torch.equal(r['m'],a['m']) for r,a in zip(traces['E'],traces['A'])),
                'STOP_DEGENERATE_MEDIATOR_AXIS: all100 donor tensors equal')
        outputs={};stage_rows={};cuts={}
        for name,q,r in (('EE','E','E'),('AA','A','A'),('AE','A','E'),('EA','E','A')):
            field=StageEdge(b,q,traces,r)
            cut=segment(initial,field,0,25,False);field.complete()
            require(torch.equal(cut[:,:,141:],natural['E'][:,:,141:]),'All four cut E equal reference R')
            if name in ('EE','AA'):
                require(torch.equal(cut[:,:,:141],natural[q][:,:,:141]),'Edge-replayed diagonal G equals natural donor G')
            cuts[name]=b.array_hash(cut);stage_rows[name]=field.rows
            outputs[name]=segment(cut,plain('E'),25,50,True).detach().clone()
        require(all(torch.equal(v[:,:,141:],outputs['EE'][:,:,141:]) for v in outputs.values()),'Four cold34 E equality')
        refs={row['track']:row for row in b.carry_receipts if row['case_id']==key}
        import json
        old_cuts=json.loads(b.checked(b.plan['reference_cut_controls'][key]).read_text('utf-8'))
        require(cuts['EE']==old_cuts['state_hashes']['EE'] and cuts['AA']==old_cuts['state_hashes']['EA'],
                'Replayed full cut bytes match prior C00/C01, including uncommitted tail states')
        controls={}
        for name in ('EE','AA'):
            with b.np.load(b.checked(refs[name]['file']),allow_pickle=False) as z:ref=z['prediction'].copy()
            now=outputs[name][0,:30].cpu().numpy()
            require(now.dtype==ref.dtype and b.array_hash(now)==b.array_hash(ref[:30]),'Replayed diagonal first30 exactly matches carried '+name)
            # The original prediction file commits30 first-window frames; full34
            # is compared to source-faithful natural G/referenceE suffix below.
            anchor=torch.cat((natural['E' if name=='EE' else 'A'][:,:,:141],natural['E'][:,:,141:]),-1)
            require(cuts[name]==b.array_hash(anchor),'Replayed diagonal full cut identity before original suffix')
            controls[name]=b.array_hash(now)
        # Same cut plus identical pure-R suffix establishes full34 identity
        # without an extra uncounted natural-suffix model replay.
        b.role.save('edge_controls/'+key+'.json',dict(case_id=key,aliases=ALIASES,noise=list(noise),
            boundary='after_completed_outer24',trace_payload_bytes=payload,cut_hashes=cuts,
            diagonal_first30=controls,full34_identity_basis='byte_equal_full_cut_and_identical_original_R_suffix',
            donor_stage_m={k:[b.array_hash(x['m']) for x in v] for k,v in traces.items()},
            recipient_stage_witnesses=stage_rows,actual_root_calls=1000,
            nodes=dict(donors=200,four_edge_prefixes=400,four_R_suffixes=400)))
        b.edge_cache[key]=dict(noise=noise,outputs={k:outputs[k] for k in NEW},remaining=set(NEW))
        b.expected_calls=1000
    else:b.expected_calls=0
    cache=b.edge_cache[key];require(cache['noise']==noise and track in cache['remaining'],'Shared graph noise and once-only branch')
    cache['remaining'].remove(track);value=cache['outputs'][track].clone()
    if not cache['remaining']:del b.edge_cache[key]
    return value


def full_controls(b,captures):
    require(not b.edge_cache,'All shared branches consumed once')
    for case in facade().cases():
        hashes={}
        for track in TRACKS:
            with b.np.load(b.checked(captures[case['id'],track]),allow_pickle=False) as z:a=z['prediction'].copy()
            require(a.shape==(60,192),'Complete60 before E negative control')
            hashes[track]=b.array_hash(a[:,141:])
        require(len(set(hashes.values()))==1,'All four full60 E exactly equal')
        b.role.save('edge_controls/'+case['id']+'_full_E.json',dict(case_id=case['id'],frames=60,E_hashes=hashes,byte_equal=True))


def read_carried_comparison(consumer,plan):
    original=consumer.read(plan['carried_comparison_index']['path'],binding=plan['carried_comparison_index'],owned=False)
    value=copy.deepcopy(original['comparisons']['EA_vs_EE'])
    for field in ('all_cost_differences','regressions'):
        part=value[field];rows=[]
        for item in part['parts']:rows.extend(consumer.read(item['path'],binding=item,owned=False))
        require(len(rows)==part['length'] and facade().digest(rows)==part['canonical_sha256'],'Original carried comparison canonical list')
        value[field]=rows
    require(value['baseline_track']=='EE' and value['candidate_track']=='EA','Exact prior C01/C00 comparison')
    value['candidate_track']='AA'
    return value


def decision(role):
    import time
    from assets.c010_current_complete_metrics_decision_once_v1 import adapted_consumer
    from assets import consume_c010_auxiliary_bundle_quality_v1 as Original
    Parent=adapted_consumer(role.out,role.out,lambda consumer:role.check())
    collect=compile_method(Original,'Consumer','collect',{
        "len(jobs_file['jobs']) == len(metrics_file['cases']) == 30":"len(jobs_file['jobs']) == len(metrics_file['cases']) == 40"},dict(C=facade()))
    class Consumer(Parent):pass
    Consumer.collect=collect
    consumer=Consumer(role.out);consumer.out.mkdir();error=None
    try:
        payload=consumer.collect();comparisons=compare_new(payload)
        comparisons['AA_vs_EE']=read_carried_comparison(consumer,role.plan)
        require(sum(len(v['all_cost_differences']) for v in comparisons.values())==17340,'Five new plus one carried complete comparison')
        indexed,_,_=quality_validator()(payload);values={k:[] for k in TRACKS}
        for case in facade().cases():
            for track in TRACKS:
                m=indexed[case['id'],track]
                J=math.fsum(m['native173'][k] for k in role.plan['cold_metric_fields'])/3
                values[track].append(dict(case_id=case['id'],source=case['source_key'],seed=case['seed'],value=J))
        sources={}
        for start in facade().STARTS:
            source='val_chain_%05d'%start
            means={k:math.fsum(x['value'] for x in v if x['source']==source)/2 for k,v in values.items()}
            sources[source]=dict(means=means,Q=means['AE']-means['EE'],M=means['EA']-means['EE'],
                interaction=means['AA']-means['AE']-means['EA']+means['EE'],total=means['AA']-means['EE'])
        consumer.write(consumer.out/'causal_contrasts.json',dict(aliases=ALIASES,values=values,sources=sources,
            H_Q=all(x['Q']>0 for x in sources.values()),scope='CONTROLLED_EDGE_FORCING_NOT_PURE_G_OR_NATURAL_MEDIATION'))
        result=dict(schema='c010_clean_E_edge_full_panel_v1',comparisons=comparisons,aliases=ALIASES,
            new_generation_root_calls=22000,new_risk_calls=0,new_cost_coordinates=14450,carried_cost_coordinates=2890,
            displayed_cost_coordinates=17340,new_core_checks=25,carried_core_checks=5,
            standalone_new_calls_per_case=dict(B10=900,B01=1000),carried_provenance=role.plan['carry_graph_provenance'],
            naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED',default_promotion=False,
            automatic_training_extension=False,historical_host_native_unknowns='PRESERVED',
            decision='FULL_EDGE_CAUSAL_PANEL_COMPLETE_NOT_RECIPE_OR_RUNTIME_ADMISSION')
        consumer.write(consumer.out/'index.json',consumer.pack(result))
        require(consumer.unpack(consumer.read(consumer.out/'index.json'))==result,'All17340 costs, gains and equalities lossless')
    except BaseException as exc:error=type(exc).__name__+': '+str(exc);raise
    finally:
        consumer.write(consumer.out/'consumer_status.json',dict(status='COMPLETE' if error is None else 'STOP',error=error,
            input_bytes=consumer.input_bytes,output_bytes=consumer.output_bytes,elapsed_seconds=time.monotonic()-consumer.started,
            new_model_calls=0,new_measurements=0,new_comparisons=5,carried_comparisons=1),terminal=True)
