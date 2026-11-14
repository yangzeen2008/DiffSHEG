"""Targeted new CUDA-completion failure bookkeeping, using fake APIs only."""
import importlib.util
import json
from pathlib import Path
import sys
import types

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
path=Path(__file__).with_name('c010_antithetic_full_training_scope_v1.py')
spec=importlib.util.spec_from_file_location('new_full_scope_fixture_helpers',path)
H=importlib.util.module_from_spec(spec);spec.loader.exec_module(H)


def main():
    out=ROOT/'logs/c010_antithetic_full_training_scope_CPU_20261107_v1'
    t,guard,scoped,core,calls,sealed,_=H.facade(out)
    def boundary(self,budget):
        self.counter.clip_start();self.original_clip([self.trainer.encoder])
        self.counter.step_start();self.trainer.opt_encoder.step()
        if calls['step']==6:raise RuntimeError('CPU simulated CUDA synchronize failure after Adam returned')
        self.counter.step_end()
    core.optimizer_boundary=types.MethodType(boundary,core)
    try:
        for index in range(11):H.pair(scoped,10,index)
        H.rejected(lambda:H.pair(scoped,10,11))
        assert guard.step_attempts==guard.step_completed==6
        assert scoped.counter.step_attempts==6 and scoped.counter.steps_completed==5
        assert scoped.counter.possible_partial_step and guard.failed
        H.rejected(lambda:scoped.optimizer_boundary(None));assert calls['step']==6
        observation=dict(API_Adam_returned=guard.step_completed,native_completed_updates=scoped.counter.steps_completed,
                         possible_partial_step=True,actual_updates_certified=None)
    finally:guard.close()
    assert 'torch' not in sys.modules
    value=dict(status='PASS_NEW_ASYNC_STEP_COMPLETION_DELTA_CPU_ONLY',check_groups=1,
        observation_is_synthetic=True,observation=observation,
        previous_six_full_scope_groups_rerun=False,previous_numerical_suites_rerun=False,
        Torch_imported=False,real_model_calls=0,real_VJPs=0,real_updates=0,
        processes_launched=0,GPU_queries=0,automatic_retry=False,queue=[])
    with (out/'async_completion_delta_v1.json').open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
    print(json.dumps(value))


if __name__=='__main__':main()
