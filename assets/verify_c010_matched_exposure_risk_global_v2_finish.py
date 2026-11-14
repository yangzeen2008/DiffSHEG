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
        prior=S.evaluation_port();current=clone(F.evaluation_port,S=SimpleNamespace(evaluation_port=lambda:prior))()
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
        with (A.PREP/'risk_global_final_control_result.json').open('x',encoding='utf-8') as stream:json.dump(result,stream,indent=2)
        print(json.dumps(dict(status=result['status'],checks=len(result['checks']),identity=result['identity'])))

if __name__=='__main__':main()
