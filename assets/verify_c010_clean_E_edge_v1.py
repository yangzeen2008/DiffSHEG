"""Only affected edge/role/carry/source controls, synthetic stdlib objects."""
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import types
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_clean_E_edge_once_lan_v1 as E
from assets import c010_clean_E_edge_math_v1 as M


class Tensor:
    def __init__(self,values):self.values=tuple(values);self.shape=(1,34,len(self.values))
    def __getitem__(self,key):return Tensor(self.values[key[-1]])
    def clone(self):return Tensor(self.values)
    def detach(self):return self
    def numel(self):return 34*len(self.values)
    def element_size(self):return 4


def main():
    plan=json.loads((E.PREP/'plan.json').read_text('utf-8'));checks=[]
    def check(name,ok):M.require(ok,name);checks.append(name)
    try:
        check('new-generation-and-bundle-only-explicit-AST-seams',callable(M.generation_method()) and callable(M.bundle_method()))
        check('original-segment-factory-reused-with-fix',M.segmented_sampler.__module__=='assets.c010_cold_state_crossover_math_v1')
        check('complete-ledger22k-not20k',plan['workload']['new_native_roots']==22000
            and plan['workload']['R_roots']==19000 and plan['workload']['A_roots']==3000
            and len(plan['carry_jobs'])==len(plan['carry_metrics'])==20 and sum(E.CAPS.values())==2700)
        check('new-five-original-pair-loop-code-object',M.compare_new.__code__ is M.H.compare_all.__code__
            and len(M.NEW_PAIRS)==5 and len(M.PAIRS)==6 and ('AA_vs_EE','EE','AA') not in M.NEW_PAIRS)
        calls=[]
        class G:
            def __init__(self,key):self.key=key;self.hooks=[]
            def register_forward_pre_hook(self,fn):
                self.hooks.append(fn)
                return types.SimpleNamespace(remove=lambda:self.hooks.remove(fn))
            def __call__(self,g,time,audio):
                args=(g,time,audio)
                for hook in self.hooks:
                    changed=hook(self,args)
                    if changed is not None:args=changed
                return Tensor([.3*args[0].values[0]+.4*args[2].values[-1]+(.1 if self.key=='E' else .2)]*141)
        class Encoder:
            def __init__(self,key):self.key=key;self.encoder_ges=G(key)
            def __call__(self,x,**kw):
                e=x.values[-1];v=.2*e+(.1 if self.key=='E' else .3);time=kw['timesteps'].values[0]
                audio=Tensor([7. if self.key=='E' else 9.]+[e-time*v]*51)
                g=self.encoder_ges(Tensor(x.values[:141]),kw['timesteps'],audio)
                calls.append(self.key);return Tensor(g.values+(v,)*51)
        fake=types.SimpleNamespace(equal=lambda a,b:a.values==b.values,
            cat=lambda xs,dim:Tensor(sum((x.values for x in xs),())),
            isfinite=lambda a:types.SimpleNamespace(all=lambda:all(math.isfinite(x) for x in a.values)))
        digest=lambda x:M.facade().digest(x.values)
        b=types.SimpleNamespace(torch=fake,array_hash=digest,current_hook=lambda *a:None,
            role=types.SimpleNamespace(counts={'new_generation_root_calls':0}),
            models={k:types.SimpleNamespace(encoder=Encoder(k)) for k in ('E','A')})
        traces=dict(E=[],A=[])
        def time(i):return Tensor([(i//4)+[0.,.5,.5,1.][i%4]])
        def state(e):return Tensor((.4,)*141+(e,)*51)
        for key in ('E','A'):
            field=M.StageEdge(b,key,traces)
            for i in range(100):field(state(.5+i*.01+(0. if key=='E' else .3)),timesteps=time(i))
            field.complete()
        for q,r in [('E','E'),('A','A'),('A','E'),('E','A')]:
            field=M.StageEdge(b,q,traces,r)
            for i in range(100):
                out=field(state(traces['E'][i]['e'].values[-1]),timesteps=time(i))
                check_value=out.values[-51:]==traces['E'][i]['v'].values
                M.require(check_value,'Actual returned reference E in synthetic role')
            field.complete()
            check('actual-port-and-reference-E-'+q+r,len(field.rows)==100
                and all(x['m_hash']==digest(traces[r][i]['m']) and x['audio']==traces[q][i]['audio'] for i,x in enumerate(field.rows)))
        check('two-equal-times-retain-distinct-stage-mediators',traces['A'][1]['time']==traces['A'][2]['time']
            and digest(traces['A'][1]['m'])!=digest(traces['A'][2]['m']))
        check('prefix600-full-root-hooks-accounted',len(calls)==b.role.counts['new_generation_root_calls']==600
            and all(not x.encoder.encoder_ges.hooks for x in b.models.values()))
        def rejects(name,action):
            try:action()
            except (ValueError,RuntimeError):checks.append(name);return
            raise AssertionError('Expected refusal: '+name)
        bad=M.StageEdge(b,'A',traces,'E')
        rejects('wrong-stage-time-rejected',lambda:bad(state(.5),timesteps=Tensor([-1.])))
        rejects('wrong-reference-E-rejected',lambda:bad(state(9.),timesteps=time(0)))
        # Independent stdlib JSON fixture, no real metrics or Q evaluation.
        parts={'cost':[{'coordinate':'synthetic','difference':1.}], 'reg':[{'coordinate':'synthetic','difference':1.}]}
        packed={k:dict(length=len(parts[v]),canonical_sha256=M.facade().digest(parts[v]),parts=[{'path':v,'bytes':1,'sha256':'fixture'}])
                for k,v in [('all_cost_differences','cost'),('regressions','reg')]}
        packed.update(baseline_track='EE',candidate_track='EA')
        reads=[]
        class Consumer:
            def read(self,path,**kw):
                reads.append((path,kw))
                return {'comparisons':{'EA_vs_EE':copy.deepcopy(packed)}} if path=='index' else copy.deepcopy(parts[path])
        carried=M.read_carried_comparison(Consumer(),{'carried_comparison_index':{'path':'index'}})
        check('old-comparison-lossless-carry-only-no-Q',len(reads)==3 and carried['candidate_track']=='AA'
            and carried['all_cost_differences']==parts['cost'] and all(not x[1]['owned'] for x in reads))
        original=packed['regressions']['canonical_sha256'];packed['regressions']['canonical_sha256']='invalid'
        rejects('changed-carried-canonical-list-rejected',lambda:M.read_carried_comparison(Consumer(),{'carried_comparison_index':{'path':'index'}}))
        packed['regressions']['canonical_sha256']=original
        manifest=dict(execution_enabled=True,training_authorized=False,output_root=str(E.PREP/'unactivated_IO'),writer_pid=1,
            archived_source_names=[],read_only_files=[],read_only_trees=[],generation_gated_files=[],protocol_sha256=M.facade().digest('fixture'))
        io=E.IO(E.PREP/'unactivated_IO',manifest,role='worker')
        check('new-control-create-once-worker-and-all-six-output-rules',all(io.rules['edge_controls/'+c['id']+'_full_E.json']['mode']=='create_once'
            for c in M.facade().cases()) and all('quality_decision/comparisons_'+label+'_all_cost_differences_011.json' in io.rules for label,_,_ in M.PAIRS))
        # Verify exact used sources, not a repeat of any old suite.
        for relative,sha in plan['source_bindings'].items():M.require(E.binding(ROOT/relative)['sha256']==sha,'Frozen source '+relative)
        ps="$e=$null;[System.Management.Automation.Language.Parser]::ParseFile('"+str(E.PREP/'launch.ps1')+"',[ref]$null,[ref]$e)|Out-Null;if($e){throw ($e|Out-String)}"
        parsed=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',ps],capture_output=True,text=True,timeout=15)
        check('actual-PowerShell-parse-only',parsed.returncode==0)
        check('no-neural-array-import-or-actual-evaluation',not any(k in sys.modules for k in ('torch','numpy','scipy')))
        result=dict(status='PASS_AFFECTED_CONTROLS_ONLY_NOT_RESEARCH',checks=checks,plan_binding=E.binding(E.PREP/'plan.json'),
            source_bindings=plan['source_bindings'],synthetic_only=True,scientific_quality_evidence=False,
            model_calls=0,new_real_metrics=0,new_real_Q_evaluations=0)
        E.save(E.PREP/'control_result.json',result)
        E.save(E.PREP/'start_AUTHORIZED.json',dict(status='AUTHORIZED_ONCE_FROZEN_CLEAN_E_EDGE',standing_autonomy_authorized=True,
            plan_binding=E.binding(E.PREP/'plan.json'),control_binding=E.binding(E.PREP/'control_result.json')))
        print(json.dumps(dict(status=result['status'],checks=len(checks),actual_models=0)))
    except BaseException as exc:
        E.save(E.PREP/'control_STOP.json',dict(status='STOP_AFFECTED_CONTROLS_NOT_RESEARCH',error=repr(exc),checks_completed=checks));raise

if __name__=='__main__':main()
