"""Affected routing/source controls only. No actual arrays, model or old suite."""
import ast
import copy
import json
from pathlib import Path
import struct
import subprocess
import sys
import types
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_cold_state_crossover_once_lan_v1 as E
from assets import c010_cold_state_crossover_math_v1 as M


def main():
    plan=json.loads((E.PREP/'plan.json').read_text('utf-8'));checks=[]
    def check(name,condition):
        M.require(condition,name);checks.append(name)
    try:
        from utils import c010_arm_screen_gate as G
        check('primary-is-exact-native173-not-segment-field',set(plan['cold_metric_fields'])<=G.native_fields())
        check('complete-new-generation-and-bundle-AST-seams',callable(M.generation_method()) and callable(M.bundle_method()))
        check('new-actual-vs-carried-vs-standalone-ledger',plan['workload']['neural_root_calls']==24000 and plan['workload']['R_calls']==23000
            and plan['workload']['A_calls']==1000 and plan['workload']['new_three_standalone_calls']==26000
            and len(plan['carry_metrics'])==len(plan['carry_jobs'])==10 and sum(E.CAPS.values())==2700)
        # Run the actual source-derived RK4 loop using scalar fake Torch only.
        with zipfile.ZipFile(plan['spec']['source_archive']['path']) as z:source=z.read('models/flow_matching.py').decode('utf-8')
        cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='FlowMatching')
        node=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='sample_with_inpaint'))
        node.decorator_list=[]
        f32=lambda x:struct.unpack('f',struct.pack('f',x))[0]
        class Scalar(float):
            def item(self):return float(self)
            def clone(self):return float(self)
        class Vector(list):
            def __mul__(self,v):return Vector(f32(x*v) for x in self)
        fake=types.SimpleNamespace(randn=lambda *a,**k:.25,randn_like=lambda x:0.,
            linspace=lambda a,b,n,**k:[Scalar(f32(a+(b-a)*i/(n-1))) for i in range(n)],
            full=lambda shape,v,**k:Vector([f32(v)]))
        control_source=ast.unparse(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])))+'\n'
        path=E.PREP/'sampler_control_source.py'
        with path.open('x',encoding='utf-8') as f:f.write(control_source)
        ns=dict(torch=fake,normalize_prefix_condition=lambda img,y:y)
        exec(compile(control_source,str(path),'exec'),ns)
        original=ns['sample_with_inpaint'];segment=M.segmented_sampler(original)
        sampler=types.SimpleNamespace(sample_steps=50,use_rk4=True,prefix_condition=True,_infer_device=lambda *a:'cpu',
            _blend_inpaint_release=lambda x,*a:x,_repair_axis_angle_output=lambda x,*a:x)
        calls=[]
        def field(x,**kw):calls.append(kw['timesteps'][0]);return .3*x+.0001*kw['timesteps'][0]
        full=original(sampler,field,(1,),{},dict(gt=None),False,'cpu');all_times=list(calls);calls.clear()
        mid=segment(sampler,field,(1,),{},dict(gt=None),False,'cpu',initial=Scalar(.25),fixed_noise=None,start=0,end=25,finish=False)
        check('prefix-exact100-not-k4-state',len(calls)==100)
        final=segment(sampler,field,(1,),{},dict(gt=None),False,'cpu',initial=Scalar(mid),fixed_noise=None,start=25,end=50,finish=True)
        check('segmented-original-full-grid-bit-identical-no-extra-calls',final==full and calls==all_times and len(calls)==200)
        check('same-midpoint-time-distinct-completed-step-context',calls[99]==calls[100])
        # Only extract invented JSON constructors, never the old suite/main.
        from utils import c010_auxiliary_bundle_prepare_v1 as C
        from utils import c010_auxiliary_bundle_quality_v1 as Q
        tree=ast.parse((ROOT/'assets/verify_c010_auxiliary_bundle_quality_semantics_v1.py').read_text('utf-8'))
        old_main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        defs=[copy.deepcopy(n) for n in old_main.body if isinstance(n,ast.FunctionDef) and n.name in ('definition','fixture')]
        scope=dict(C=C,G=G,Q=Q,copy=copy,sources={c['source_key']:dict(synthetic_source_only=True,key=c['source_key']) for c in C.cases()})
        exec(compile(ast.fix_missing_locations(ast.Module(body=defs,type_ignores=[])),'<invented-crossover-JSON-only>','exec'),scope)
        payload=scope['fixture']();records=[];receipts=[]
        for track,origin in [('EE','E9'),('AA','A_nine'),('AE','B_four'),('EA','A_nine')]:
            for row in payload['records']:
                if row['track']==origin:r=copy.deepcopy(row);r['track']=track;records.append(r)
            for row in payload['generation_receipts']:
                if row['track']==origin:r=copy.deepcopy(row);r['track']=track;receipts.append(r)
        payload.update(records=records,generation_receipts=receipts)
        compared=M.compare_all(payload)
        check('six-original-pair-loops17340-costs30-cores',len(compared)==6
            and sum(len(x['all_cost_differences']) for x in compared.values())==17340
            and sum(len(x['benefit_checks']) for x in compared.values())==30)
        for mutation in ('missing','noise'):
            bad=copy.deepcopy(payload)
            if mutation=='missing':bad['records'].pop()
            else:bad['generation_receipts'][0]['noise_sha256']=C.digest('different')
            refused=False
            try:M.compare_all(bad)
            except ValueError:refused=True
            check('changed-'+mutation+'-rejected',refused)
        # Constructor-only rule extension check; not a new audit-hook runtime certificate.
        fake_root=E.PREP/'unactivated_IO_rule_scope'
        manifest=dict(execution_enabled=True,training_authorized=False,output_root=str(fake_root),writer_pid=1,
            archived_source_names=[],read_only_files=[],read_only_trees=[],generation_gated_files=[],protocol_sha256=C.digest('synthetic'))
        io=E.IO(fake_root,manifest,role='worker')
        check('new-cross-controls-create-once-worker-only',all(io.rules['cross_controls/'+c['id']+'.json']['writers']==['worker']
            and io.rules['cross_controls/'+c['id']+'.json']['mode']=='create_once' for c in C.cases()))
        check('six-comparison-output-rules-present',all('quality_decision/comparisons_'+label+'_all_cost_differences_011.json' in io.rules for label,_,_ in M.PAIRS))
        ps="[System.Management.Automation.Language.Parser]::ParseFile('"+str(E.PREP/'launch.ps1')+"',[ref]$null,[ref]$e)|Out-Null; if($e){throw ($e|Out-String)}"
        parsed=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command','$e=$null;'+ps],capture_output=True,text=True,timeout=15)
        check('actual-launch-PowerShell-parse-only',parsed.returncode==0)
        check('no-neural-array-library-import',not any(k in sys.modules for k in ('torch','numpy','scipy')))
        result=dict(status='PASS_AFFECTED_CONTROLS_ONLY_NOT_RESEARCH',checks=checks,
            plan_binding=E.binding(E.PREP/'plan.json'),source_bindings=plan['source_bindings'],synthetic_only=True,
            scientific_quality_evidence=False,neural_or_array_imports=False,model_calls=0,
            IO_scope='New constructor/rule extension only; inherited audit runtime not rerun or newly certified')
        E.save(E.PREP/'control_result.json',result)
        E.save(E.PREP/'start_AUTHORIZED.json',dict(status='AUTHORIZED_ONCE_FROZEN_COLD_STATE_CROSSOVER',
            standing_autonomy_authorized=True,plan_binding=E.binding(E.PREP/'plan.json'),control_binding=E.binding(E.PREP/'control_result.json')))
        print(json.dumps(dict(status=result['status'],checks=len(checks),actual_models=0)))
    except BaseException as exc:
        E.save(E.PREP/'control_STOP.json',dict(status='STOP_AFFECTED_CONTROLS_NOT_RESEARCH',error=repr(exc),checks_completed=checks))
        raise

if __name__=='__main__':main()
