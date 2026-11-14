"""Bounded shared128-feature banks at the original G input; no work at import."""
import json
from assets import c010_clean_E_edge_math_v1 as E

H=E.H
TRACKS=E.TRACKS
NEW=E.NEW
PAIRS=E.PAIRS
NEW_PAIRS=E.NEW_PAIRS
ALIASES=dict(EE='D00',AA='D11',AE='D10',EA='D01')
require=E.require
clone=E.clone
rewritten=E.rewritten
compile_method=E.compile_method
facade=E.facade
quality_validator=E.quality_validator
bundle_method=E.bundle_method
compare_new=E.compare_new
segmented_sampler=E.segmented_sampler


def check_trace_bytes(size):require(size<=8<<20,'Per-case compressed numeric trace8MiB')


def trace_bytes(bank):
    require(set(bank)=={'C','R','A','old'},'Only declared trace banks')
    require(all(set(x)=={'e','v','m','h','z','time'} for x in bank['R']), 'Reference bank schema')
    require(all(set(x)=={'h','z','time'} for x in bank['A']), 'Candidate feature bank only, no E/m duplicates')
    return bank['C'].numel()*bank['C'].element_size()+sum(v.numel()*v.element_size()
        for rows in (bank['R'],bank['A']) for row in rows for v in row.values() if hasattr(v,'numel'))


class FrontStage:
    def __init__(self,b,p,a,bank,reference=False,self_source=False):
        self.b=b;self.p=p;self.a=a;self.bank=bank;self.reference=reference;self.self_source=self_source
        self.calls=0;self.rows=[]
        require(not self_source or (p=='A' and a=='A' and not reference),'Only declared D11 self source')

    def __call__(self,x,**kw):
        b=self.b;torch=b.torch;i=self.calls;bank=self.bank
        require(i<100,'Exactly100 original prefix stages')
        time_hash=b.array_hash(kw['timesteps']);e=x[:,:,141:].detach().clone();captured=[]
        expected=bank['old']['recipient_stage_witnesses']['EE' if self.p=='E' else 'AE'][i]
        require(time_hash==expected['time'],'Exact authenticated prior stage/time order')
        if not self.reference:
            ref=bank['R'][i]
            require(time_hash==ref['time'] and torch.equal(e,ref['e']),'Actual reference E and same RK stage')
        def port(module,args):
            require(len(args)>=3 and not captured,'Exactly one original G port')
            audio=args[2]
            require(tuple(audio.shape)==(1,34,307) and bool(torch.isfinite(audio).all()),'Finite original G307 input')
            raw=audio[:,:,:128];feat=audio[:,:,128:256];own_z=b.array_hash(audio[:,:,:256])
            require(torch.equal(raw,bank['C']) and own_z==expected['audio'],'Unchanged rawC and exact own frontend source identity')
            if self.reference:
                captured.append(dict(h=feat.detach().clone(),m=audio[:,:,256:].detach().clone(),z=own_z));return None
            if self.self_source:
                require(len(bank['A'])==i,'Create candidate stage feature once in D11')
                bank['A'].append(dict(h=feat.detach().clone(),z=own_z,time=time_hash))
            selected=bank['R'][i] if self.a=='E' else bank['A'][i]
            require(selected['time']==time_hash and tuple(selected['h'].shape)==(1,34,128),'Matched compressed frontend feature')
            prefix=torch.cat((bank['C'],selected['h']),-1)
            replacement=torch.cat((prefix,bank['R'][i]['m']),-1)
            used=b.array_hash(prefix)
            require(used==selected['z'] and torch.equal(replacement[:,:,256:],bank['R'][i]['m']),
                    'Exact selected frontend and fixed actual clean-E')
            captured.append(dict(own_z_hash=own_z,used_z_hash=used,feature_source=self.a,recipient=self.p,
                C_hash=b.array_hash(raw),m_R_hash=b.array_hash(bank['R'][i]['m']),E_R_hash=b.array_hash(e),time=time_hash))
            return args[:2]+(replacement,)+args[3:]
        handle=b.models[self.p].encoder.encoder_ges.register_forward_pre_hook(port)
        try:
            b.current_hook(None,());b.role.counts['new_generation_root_calls']+=1
            out=b.models[self.p].encoder(x,**kw)
        finally:handle.remove()
        require(len(captured)==1,'Actual G entry observed once')
        if self.reference:
            require(len(bank['R'])==i,'Create reference stage once')
            bank['R'].append(dict(e=e,v=out[:,:,141:].detach().clone(),m=captured[0]['m'],h=captured[0]['h'],z=captured[0]['z'],time=time_hash))
        else:
            self.rows.append(captured[0]);out=torch.cat((out[:,:,:141],bank['R'][i]['v']),-1)
        self.calls+=1
        return out

    def complete(self):require(self.calls==100,'Complete100 stage-bound root calls')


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
        'self.generation_model_calls == 24000':'self.generation_model_calls == 21000',
    },dict(C=f,sample=sample))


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
    if key not in b.front_cache:
        require(track=='AE' and not bool(condition['outpainting_mask'].any()),'One shared cold graph, no warm forcing')
        if b.segment is None:b.segment=segmented_sampler(type(t.diffusion).sample_with_inpaint)
        def seg(state,field,start,end,finish):
            return b.segment(t.diffusion,field,(1,34,192),kwargs,condition,False,b.device,
                initial=state,fixed_noise=fixed,start=start,end=end,finish=finish)
        old=json.loads(b.checked(b.plan['reference_front_controls'][key]).read_text('utf-8'))
        bank=dict(C=kwargs['audio_emb'].detach().clone(),R=[],A=[],old=old)
        require(tuple(bank['C'].shape)==(1,34,128),'Original128 raw audio')
        field=FrontStage(b,'E','E',bank,reference=True)
        natural_R=seg(initial,field,0,25,False);field.complete()
        cuts={};witnesses={}
        for name,p,a,self_source in [('AA','A','A',True),('EE','E','E',False),('AE','A','E',False),('EA','E','A',False)]:
            field=FrontStage(b,p,a,bank,self_source=self_source)
            cuts[name]=seg(initial,field,0,25,False);field.complete();witnesses[name]=field.rows
            require(torch.equal(cuts[name][:,:,141:],natural_R[:,:,141:]),'All four cut E equal actual reference')
        payload=trace_bytes(bank);check_trace_bytes(payload)
        hashes={k:b.array_hash(v) for k,v in cuts.items()}
        require(hashes['EE']==old['cut_hashes']['EE'] and hashes['AA']==old['cut_hashes']['AE'],
                'Exact old B00/B10 full192 cut identity, not B11')
        outputs={k:seg(v,plain('E'),25,50,True).detach().clone() for k,v in cuts.items()}
        require(all(torch.equal(v[:,:,141:],outputs['EE'][:,:,141:]) for v in outputs.values()),'Four cold34 E outputs equal')
        refs={r['track']:r for r in b.carry_receipts if r['case_id']==key};original={}
        for name in ('EE','AA'):
            with b.np.load(b.checked(refs[name]['file']),allow_pickle=False) as z:ref=z['prediction'].copy()
            now=outputs[name][0,:30].cpu().numpy()
            require(now.dtype==ref.dtype and b.array_hash(now)==b.array_hash(ref[:30]),'Original diagonal first30 bytes')
            original[name]=b.array_hash(now)
        b.role.save('front_controls/'+key+'.json',dict(case_id=key,aliases=ALIASES,noise=list(noise),
            boundary='after_completed_outer24',trace_numeric_bytes=payload,cut_hashes=hashes,original_first30=original,
            full34_diagonal_identity='Derived from exact historical full192 cut and same original R suffix; uncommitted historical4 frames not read',
            frontend_stage_hashes=dict(R=[x['z'] for x in bank['R']],A=[x['z'] for x in bank['A']]),
            recipient_stage_witnesses=witnesses,actual_root_calls=900,
            nodes=dict(R_reference=100,A_D11_also_frontend_source=100,three_other_edge_prefixes=300,four_R_suffixes=400)))
        b.front_cache[key]=dict(noise=noise,outputs={k:outputs[k] for k in NEW},remaining=set(NEW))
        b.expected_calls=900
    else:b.expected_calls=0
    cached=b.front_cache[key];require(cached['noise']==noise and track in cached['remaining'],'Exact shared noise/once-only branch')
    cached['remaining'].remove(track);value=cached['outputs'][track].clone()
    if not cached['remaining']:del b.front_cache[key]
    return value


full_controls=rewritten(E.full_controls,{
    "not b.edge_cache":"not b.front_cache",
    "'edge_controls/'":"'front_controls/'",
})
read_carried_comparison=rewritten(E.read_carried_comparison,{
    "original['comparisons']['EA_vs_EE']":"original['comparisons']['AE_vs_EE']",
    "value['candidate_track']=='EA'":"value['candidate_track']=='AE'",
    'Exact prior C01/C00 comparison':'Exact prior B10/B00 comparison',
})
decision=rewritten(E.decision,{
    "Q=means['AE']-means['EE'],M=means['EA']-means['EE']":"P=means['AE']-means['EE'],F=means['EA']-means['EE']",
    "H_Q=all(x['Q']>0 for x in sources.values())":"H_private_sign=all(sources[k]['P']*role.plan['private_sign_by_source'][k]>0 for k in sources)",
    "scope='CONTROLLED_EDGE_FORCING_NOT_PURE_G_OR_NATURAL_MEDIATION'":"scope='FIXED_LATENT_FRONTEND_EDGE_NOT_INTRINSIC_COMPONENT_BLAME'",
    "schema='c010_clean_E_edge_full_panel_v1'":"schema='c010_shared_audio_receiver_full_panel_v1'",
    'new_generation_root_calls=22000':'new_generation_root_calls=21000',
    'dict(B10=900,B01=1000)':'dict(D10=900,D01=1000)',
    'FULL_EDGE_CAUSAL_PANEL_COMPLETE_NOT_RECIPE_OR_RUNTIME_ADMISSION':'FULL_SHARED_AUDIO_RECEIVER_PANEL_COMPLETE_NOT_RECIPE_OR_RUNTIME_ADMISSION',
},ALIASES=ALIASES,read_carried_comparison=read_carried_comparison)
