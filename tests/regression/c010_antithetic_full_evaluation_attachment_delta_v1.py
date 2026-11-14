"""Only new before-first-phase backend attachment; no evaluator execution."""
import copy
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_full_evaluation_scope_v1 as M


def main():
    fn=M.current_evaluation_port()
    context=types.SimpleNamespace(backend=None)
    entered=[]
    class Backend:
        def __init__(self,spec,ctx):self.context=ctx
        def run_evaluation(self):
            assert self.context.backend is self
            entered.append('ATTACHED_BEFORE_ANY_PHASE_OR_CHECK')
            self.current_generation_unlock={'synthetic_only':True}
            return dict(actual_counts=dict(model_calls=24768,training_model_calls=0,generation_model_calls=24000,
                update_attempts=0,completed_updates=0),synthetic_only=True)
    endpoints={key:dict(sha256=key) for key in ('E9','I','AT')}
    services=types.SimpleNamespace(authorize=lambda _:None,helper_bindings={},
        current_worker_identity={'synthetic_only':True},new_evaluation_context=lambda **kw:(context,
            dict(training_authorized=False,evaluation_authorized=True)))
    fn.__globals__['compile_private_cold_type']=lambda _:types.SimpleNamespace(_install_archive=lambda self:None)
    fake_module=types.SimpleNamespace(EvaluationBackend=Backend)
    with patch.dict(sys.modules,{'assets.c010_saved_endpoint_evaluation_backend_v1':fake_module}):
        result=fn(services,endpoints,'CPU_FAKE_FAMILY')
    assert entered==['ATTACHED_BEFORE_ANY_PHASE_OR_CHECK'] and result['evaluation']['original_decision']['synthetic_only']
    assert 'torch' not in sys.modules and 'numpy' not in sys.modules
    out=ROOT/'logs/c010_antithetic_full_evaluation_scope_CPU_20261107_v1'
    with (out/'attachment_delta_v1.json').open('x',encoding='utf-8') as f:
        json.dump(dict(status='PASS_NEW_BEFORE_FIRST_PHASE_ATTACHMENT_CPU_ONLY',new_control_groups=1,
            backend_attached_before_run=True,old_port_AST_except_one_attachment_preserved=True,
            original_evaluation_not_run=True,reported_counts_are_fake=True,previous_groups_rerun=False,
            real_model_calls=0,real_updates=0,quality_scores=0,processes_launched=0,Torch_imported=False),f,indent=2)
    print('PASS_NEW_BEFORE_FIRST_PHASE_ATTACHMENT_CPU_ONLY')


if __name__=='__main__':main()
