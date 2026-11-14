"""Only changed compressed-bank/self-source/selector and delivery controls."""
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import types
import psutil
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_shared_audio_receiver_once_lan_v1 as E
from assets import c010_shared_audio_receiver_math_v1 as M


class Tensor:
    def __init__(self,values):self.values=tuple(values);self.shape=(1,34,len(self.values))
    def __getitem__(self,key):return Tensor(self.values[key[-1]])
    def clone(self):return Tensor(self.values)
    def detach(self):return self
    def numel(self):return 34*len(self.values)
    def element_size(self):return 4


def digest(x):return hashlib.sha256(json.dumps(x.values,separators=(',',':')).encode()).hexdigest()


def main():
    plan=json.loads((E.PREP/'plan.json').read_text('utf-8'));checks=[];me=psutil.Process()
    def check(name,ok):M.require(ok,name);checks.append(name)
    def rejects(name,fn):
        try:fn()
        except (ValueError,RuntimeError):checks.append(name);return
        raise AssertionError('Expected rejection: '+name)
    try:
        check('new-generation-and-bundle-exact-AST-seams',callable(M.generation_method()) and callable(M.bundle_method()))
        check('unchanged-original-pair-math-code-object',M.compare_new.__code__ is M.H.compare_all.__code__ and len(M.NEW_PAIRS)==5 and len(M.PAIRS)==6)
        check('original-fixed-segment-factory-reused',M.segmented_sampler is M.E.segmented_sampler)
        check('complete-source-carry-and-21k-ledger',plan['workload']['root_calls']==21000 and plan['workload']['R_root_calls']==19000
            and plan['workload']['A_root_calls']==2000 and len(plan['carry_metrics'])==len(plan['carry_jobs'])==20
            and {x['track'] for x in plan['carry_jobs']}=={'EE','AE'} and sum(E.CAPS.values())==2700)
        check('five-source-signature-preserves-negative04000',list(plan['private_sign_by_source'].values())==[1,1,1,1,-1])
        raw=Tensor([.25]*128)
        def time(i):return Tensor([i//4+[0.,.5,.5,1.][i%4]])
        def h(key,t):return (1. if key=='E' else 2.)+.01*t
        def state(e):return Tensor([.4]*141+[e]*51)
        old={'recipient_stage_witnesses':{k:[dict(time=digest(time(i)),audio=digest(Tensor(raw.values+(h(q,time(i).values[0]),)*128)))
                    for i in range(100)] for k,q in [('EE','E'),('AE','A')]}}
        calls=[]
        class G:
            def __init__(self,key):self.key=key;self.hooks=[]
            def register_forward_pre_hook(self,fn):
                self.hooks.append(fn);return types.SimpleNamespace(remove=lambda:self.hooks.remove(fn))
            def __call__(self,g,t,audio):
                args=(g,t,audio)
                for hook in self.hooks:
                    changed=hook(self,args)
                    if changed is not None:args=changed
                value=.3*args[0].values[0]+.4*args[2].values[128]+.2*args[2].values[-1]+(.1 if self.key=='E' else .2)
                return Tensor([value]*141)
        class Encoder:
            def __init__(self,key):self.key=key;self.encoder_ges=G(key);self.raw_override=None
            def __call__(self,x,**kw):
                t=kw['timesteps'];e=x.values[-1];v=.2*e+(.1 if self.key=='E' else .3)
                audio=Tensor((self.raw_override or raw).values+(h(self.key,t.values[0]),)*128+(e-t.values[0]*v,)*51)
                g=self.encoder_ges(Tensor(x.values[:141]),t,audio);calls.append(self.key)
                return Tensor(g.values+(v,)*51)
        fake=types.SimpleNamespace(equal=lambda a,b:a.values==b.values,cat=lambda xs,dim:Tensor(sum((x.values for x in xs),())),
            isfinite=lambda a:types.SimpleNamespace(all=lambda:all(math.isfinite(x) for x in a.values)))
        b=types.SimpleNamespace(torch=fake,array_hash=digest,current_hook=lambda *a:None,
            role=types.SimpleNamespace(counts={'new_generation_root_calls':0}),models={k:types.SimpleNamespace(encoder=Encoder(k)) for k in ('E','A')})
        bank=dict(C=raw.clone(),R=[],A=[],old=old)
        reference=M.FrontStage(b,'E','E',bank,reference=True)
        for i in range(100):reference(state(.5+i*.001),timesteps=time(i))
        reference.complete()
        for name,p,a,self_source in [('D11','A','A',True),('D00','E','E',False),('D10','A','E',False),('D01','E','A',False)]:
            field=M.FrontStage(b,p,a,bank,self_source=self_source)
            for i in range(100):
                output=field(state(bank['R'][i]['e'].values[-1]),timesteps=time(i))
                expected=.3*.4+.4*h(a,time(i).values[0])+.2*bank['R'][i]['m'].values[0]+(.1 if p=='E' else .2)
                M.require(output.values[0]==expected and output.values[-51:]==bank['R'][i]['v'].values,'Synthetic selected h and reference E')
            field.complete()
            check('actual-new-port-private-and-feature-routing-'+name,len(field.rows)==100
                and all(row['used_z_hash']==bank['R' if a=='E' else 'A'][i]['z'] for i,row in enumerate(field.rows)))
        check('compressed-payload-exact-not-two-full256-banks',M.trace_bytes(bank)==5579808 and len(bank['A'])==100)
        M.check_trace_bytes(M.trace_bytes(bank))
        check('source-piggyback-no-extra-naturalA500-prefix-roots',len(calls)==b.role.counts['new_generation_root_calls']==500
            and calls.count('E')==300 and calls.count('A')==200)
        check('equal-time-stages-retain-separate-reference-E',bank['R'][1]['time']==bank['R'][2]['time']
            and digest(bank['R'][1]['m'])!=digest(bank['R'][2]['m']))
        rejects('compressed-bank8MiB-overage-rejected',lambda:M.check_trace_bytes((8<<20)+1))
        field=M.FrontStage(b,'A','E',bank)
        rejects('wrong-reference-E-rejected',lambda:field(state(9.),timesteps=time(0)))
        b.models['A'].encoder.raw_override=Tensor([.9]*128)
        rejects('changed-rawC-rejected-with-hook-removed',lambda:field(state(bank['R'][0]['e'].values[0]),timesteps=time(0)))
        b.models['A'].encoder.raw_override=None
        repeated=M.FrontStage(b,'A','A',bank,self_source=True)
        rejects('candidate-feature-source-stage-retry-rejected',lambda:repeated(state(bank['R'][0]['e'].values[0]),timesteps=time(0)))
        check('all-new-G-hooks-removed-after-success-and-errors',all(not x.encoder.encoder_ges.hooks for x in b.models.values()))
        # Changed old-comparison selector only: actual canonical math was not changed.
        rows=[{'coordinate':'invented_fixture','delta':1.}];canonical=M.facade().digest(rows)
        packed=dict(baseline_track='EE',candidate_track='AE',**{key:dict(length=1,canonical_sha256=canonical,parts=[{'path':key}]) for key in ('regressions','all_cost_differences')})
        class Consumer:
            def read(self,path,**kw):
                return dict(comparisons=dict(AE_vs_EE=copy.deepcopy(packed),EA_vs_EE={'wrong_selector':True})) if path=='index' else copy.deepcopy(rows)
        carry=M.read_carried_comparison(Consumer(),dict(carried_comparison_index=dict(path='index')))
        check('carry-old-B10-not-B01-selector-no-Q',carry['candidate_track']=='AA' and carry['all_cost_differences']==rows)
        manifest=dict(execution_enabled=True,training_authorized=False,output_root=str(E.PREP/'unactivated_IO'),writer_pid=me.pid,
            archived_source_names=[],read_only_files=[],read_only_trees=[],generation_gated_files=[],protocol_sha256=M.facade().digest('fixture'))
        io=E.IO(E.PREP/'unactivated_IO',manifest,role='worker')
        check('new-front-control-worker-once-and-six-output-rules',all(io.rules['front_controls/'+c['id']+'_full_E.json']['mode']=='create_once'
            and io.rules['front_controls/'+c['id']+'.json']['writers']==['worker'] for c in M.facade().cases())
            and all('quality_decision/comparisons_'+label+'_all_cost_differences_011.json' in io.rules for label,_,_ in M.PAIRS))
        for name,sha in plan['source_bindings'].items():M.require(E.binding(ROOT/name)['sha256']==sha,'Frozen source '+name)
        ps="$e=$null;[System.Management.Automation.Language.Parser]::ParseFile('"+str(E.PREP/'launch.ps1')+"',[ref]$null,[ref]$e)|Out-Null;if($e){throw ($e|Out-String)}"
        parsed=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',ps],capture_output=True,text=True,timeout=15)
        check('actual-PowerShell-parse-only',parsed.returncode==0)
        check('no-neural-motion-library-or-real-evaluation',not any(k in sys.modules for k in ('torch','numpy','scipy')))
        result=dict(status='PASS_AFFECTED_CONTROLS_ONLY_NOT_RESEARCH',checks=checks,plan_binding=E.binding(E.PREP/'plan.json'),
            source_bindings=plan['source_bindings'],identity=dict(pid=me.pid,create_time=me.create_time()),synthetic_only=True,
            scientific_quality_evidence=False,model_calls=0,real_metric_or_Q_calls=0)
        E.save(E.PREP/'control_result.json',result)
        E.save(E.PREP/'start_AUTHORIZED.json',dict(status='AUTHORIZED_ONCE_FROZEN_SHARED_AUDIO_RECEIVER',standing_autonomy_authorized=True,
            plan_binding=E.binding(E.PREP/'plan.json'),control_binding=E.binding(E.PREP/'control_result.json')))
        print(json.dumps(dict(status=result['status'],checks=len(checks),identity=result['identity'],actual_models=0)))
    except BaseException as exc:
        E.save(E.PREP/'control_STOP.json',dict(status='STOP_AFFECTED_CONTROLS_NOT_RESEARCH',error=repr(exc),checks_completed=checks));raise

if __name__=='__main__':main()
