"""Reproduce exactly the missing global before any input/model is reached."""
import ast
import copy
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_matched_exposure_evaluation_math_v1 as N
from assets import c010_matched_exposure_remaining_scope_v1 as S
from assets import c010_matched_exposure_remaining_risk_scope_v2 as F
from assets import c010_matched_exposure_remaining_once_lan_v2 as A
from assets.c010_matched_exposure_training_v1 import clone

def main():
    import psutil
    p=psutil.Process();began=time.monotonic()
    result=dict(status='PENDING',identity=dict(pid=p.pid,create_time=p.create_time()),checks=[],
        fake_values_only=True,models=0,array_payload_reads=0,risk_forwards=0,quality_decisions=0)
    def check(name,value):assert value,name;result['checks'].append(name)
    try:
        nodes=[]
        def compile_capture(node,namespace,filename):
            nodes.append(copy.deepcopy(node));return N.compile_node(node,namespace,filename)
        Old=clone(N.risk_type,compile_node=compile_capture)();old=Old.run;Fixed=F.risk_type();fixed=Fixed.run
        check('old-compiled-run-has-exactly-copy-unbound',F.unresolved_globals(old)=={'copy'})
        check('new-complete-run-identical-code-and-no-unresolved-global',fixed.__code__.co_code==old.__code__.co_code
            and fixed.__code__.co_consts==old.__code__.co_consts and not F.unresolved_globals(fixed))
        node=nodes[0]
        positions=[i for i,n in enumerate(node.body) if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='states' for t in n.targets)]
        assert len(positions)==1
        prefix=copy.deepcopy(node);prefix.body=prefix.body[:positions[0]+1]+ast.parse('return states').body
        source_state=dict(track='E9',root_calls=256,parameter_state=dict(fake=[1,2]))
        b=SimpleNamespace(trainer=None,training_model_calls=0,generation_model_calls=24000,model_calls=24000,
            out=ROOT/'logs/NEVER_CREATED_FAKE_RISK',torch=object(),
            carried_E9=dict(baseline=dict(E9_model_state=source_state)),_phase=lambda *args:None,
            _rng=lambda:dict(fake_host=1),_rng_hash=lambda:'fake_host_hash')
        # Only the original prefix through states executes. Empty fake receipts
        # and callbacks deliberately bypass already-tested all30/IO controls.
        common=dict(C=SimpleNamespace(check_generation_barrier=lambda rows:None),
            evaluation_risk_guard=lambda adapter:None,RiskWriter=lambda backend:object())
        bad=N.compile_node(copy.deepcopy(prefix),dict(old.__globals__,**common),'<old-risk-prefix-no-data>')
        try:bad(SimpleNamespace(backend=b,definition={},used=False,receipts=[]))
        except NameError as error:check('old-direct-NameError-copy-reproduced-before-input-model',error.name=='copy')
        else:raise AssertionError('Old prefix did not reproduce')
        good=N.compile_node(copy.deepcopy(prefix),dict(fixed.__globals__,**common),'<fixed-risk-prefix-no-data>')
        states=good(SimpleNamespace(backend=b,definition={},used=False,receipts=[]))
        check('new-prefix-reaches-identical-carried-state-no-neural',states==[source_state] and states[0] is not source_state)
        states[0]['parameter_state']['fake'][0]=99
        check('carried-state-deepcopy-independence-preserved',source_state['parameter_state']['fake']==[1,2])
        prior=S.evaluation_port();current=F.evaluation_port()
        check('whole-evaluation-code-identical-only-factory-global-changed',prior.__code__.co_code==current.__code__.co_code
            and set(prior.__globals__)==set(current.__globals__)
            and all(current.__globals__[k] is v for k,v in prior.__globals__.items() if k!='risk_type'))
        check('fresh-owner-child-and-original-CPU-role-declarations',A.OUTPUT.name.endswith('once_v2')
            and A.owner.__globals__['OUTPUT']==A.OUTPUT and A.child.__globals__['S'] is F
            and A.run_stage.__globals__['__file__']==A.__file__ and A.CPU_ENTRY.name.endswith('_v1.py'))
        check('no-Torch-NumPy-or-neural-root-created','torch' not in sys.modules and 'numpy' not in sys.modules and not A.OUTPUT.exists())
        result['status']='PASS_EXACT_RISK_GLOBAL_REPAIR_NOT_QUALITY'
    except BaseException as error:result.update(status='STOP',error=repr(error));raise
    finally:
        result['elapsed_seconds']=time.monotonic()-began
        A.PREP.mkdir(exist_ok=True)
        with (A.PREP/'risk_global_control_result.json').open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2)
        print(json.dumps(dict(status=result['status'],checks=len(result['checks']),identity=result['identity'])))

if __name__=='__main__':main()
