"""Only affected CPU entry fixture; reset argv for each simulated fresh child."""
import io
import json
import os
from pathlib import Path
import runpy
import sys
import types
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_full_evaluation_cpu_entry_v1 as E
from assets import c010_antithetic_full_evaluation_scope_v1 as M


def main():
    out=ROOT/'logs/c010_antithetic_full_evaluation_scope_CPU_20261107_v1'
    root=out/'evaluation';case=M.C.cases()[0]['id'];track=M.C.TRACKS[0];name=case+'_'+track
    job=dict(case_id=case,track=track,bundle=dict(path=str(root/'scoring_inputs'/(name+'.npz'))),
        metadata=dict(path=str(root/'scoring_inputs'/(name+'.json'))))
    runs=[];installs=[]
    class Context:
        def __init__(self,grant):self.role=grant['role'];self.root=root
        def install_io(self):installs.append(self.role)
    with patch.object(E,'EvaluationContext',Context),patch.object(M.R,'current_identity',lambda:dict(pid=202,create_time=2.)),\
         patch.object(M.R,'checked',lambda x:Path(x['path'])),patch.object(runpy,'run_path',lambda *a,**kw:runs.append((a,sys.argv[:]))),\
         patch.dict(os.environ,C010_TRAINING_NONCE='CPU_FAKE_NONCE',CUDA_VISIBLE_DEVICES=''),\
         patch.object(sys,'stdout',types.SimpleNamespace(buffer=io.BytesIO())):
        for role in ('worker','physical_scorer','decision_consumer'):
            packet=dict(role=role,job=job,assigned_metric=name,
                backend_spec=dict(metric_producer=dict(path='producer.py'),quality_consumer=dict(path='consumer.py')))
            with patch.object(sys,'argv',['entry.py','--child']),patch.object(sys,'stdin',
                types.SimpleNamespace(buffer=io.BytesIO(json.dumps(packet).encode()+b'\n'))):
                if role=='worker':
                    try:E.child_main()
                    except RuntimeError:pass
                    else:raise AssertionError('CPU entry must reject model worker')
                else:E.child_main()
    assert installs==['physical_scorer','decision_consumer'] and len(runs)==2
    assert runs[0][1][0]=='producer.py' and runs[1][1]==['consumer.py','--root',str(root)]
    assert 'torch' not in sys.modules and 'numpy' not in sys.modules
    result=dict(status='PASS_AFFECTED_CPU_ENTRY_DELTA_ONLY',new_control_groups=1,
        first_seven_groups_rerun=False,fresh_argv_per_synthetic_child=True,
        IO_before_producer_or_consumer=True,model_worker_rejected=True,processes_launched=0,
        actual_audit_installed=False,real_model_calls=0,real_updates=0,quality_scores=0,
        Torch_imported=False,NumPy_imported=False)
    with (out/'entry_delta_v1.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
