"""Only the unrun code/provenance controls after the fixture namespace STOP."""
import json
from pathlib import Path
import sys
import time
import types
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_matched_exposure_metrics_only_scope_v3 as S
from assets import c010_matched_exposure_metrics_only_once_lan_v3 as A
from assets.c010_matched_exposure_training_v1 import clone
from assets.c010_saved_endpoint_evaluation_backend_v1 import evaluation_score_method

def main():
    import copy,psutil
    p=psutil.Process();began=time.monotonic();checks=[]
    result=dict(status='PENDING',identity=dict(pid=p.pid,create_time=p.create_time()),checks=checks,
        earlier_six_controls_reused=True,fake_scalar_copy_not_repeated=True,models=0,array_reads=0,quality_measurements=0)
    def check(name,value):assert value,name;checks.append(name)
    try:
        original=evaluation_score_method();invoke=S.score_method()
        revised=dict(zip(invoke.__code__.co_freevars,[x.cell_contents for x in invoke.__closure__]))['original']
        def normalized(code):
            return code.co_code,code.co_names,tuple(normalized(x) if isinstance(x,types.CodeType) else
                ('FIXED_RISK_NEW_ENDPOINTS_COMPLETE' if x=='REUSED_COMPLETE_RISK_ROWS' else x) for x in code.co_consts)
        changed={key for key,value in original.__globals__.items() if revised.__globals__[key] is not value}
        check('original-score-code-identical-only-status-literal-and-unreferenced-compiler-self-binding',
            normalized(original.__code__)==normalized(revised.__code__) and changed=={'_score_cpu'}
            and '_score_cpu' not in original.__code__.co_names
            and normalized(original.__globals__['_score_cpu'].__code__)==normalized(revised.__globals__['_score_cpu'].__code__))
        d=json.loads((A.PREP/'definition.json').read_text());validate=clone(A.validate,_validate=lambda context,definition:True)
        check('complete-current-risk-provenance-and-cumulative-clocks-accepted',validate({},d) is True)
        bad=copy.deepcopy(d);bad['carried_evaluation_seconds']-=1
        try:validate({},bad)
        except RuntimeError:checks.append('one-second-evaluation-credit-rejected')
        else:raise AssertionError('Credited clock accepted')
        check('no-Torch-NumPy-or-new-research-root','torch' not in sys.modules and 'numpy' not in sys.modules and not A.OUTPUT.exists())
        result['status']='PASS_RESUMED_CPU_ONLY_CONTROLS_NOT_QUALITY'
    except BaseException as error:result.update(status='STOP',error=repr(error));raise
    finally:
        result['elapsed_seconds']=time.monotonic()-began
        with (A.PREP/'CPU_resumed_control_result.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
        print(json.dumps(dict(status=result['status'],checks=len(checks),identity=result['identity'])))

if __name__=='__main__':main()
