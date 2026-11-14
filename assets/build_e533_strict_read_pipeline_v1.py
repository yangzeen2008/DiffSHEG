"""Version the read boundary only; preserve all model/JVP/response code."""
from pathlib import Path
import ast,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
RUNTIME='assets/strict_common_anchor_runtime_e533_v1.py'
TARGET='assets/execute_e534_strict_common_anchor_direction00_v1.py'


def build():
    source=(ROOT/'assets/common_anchor_runtime_e530_v1.py').read_text('utf8')
    source=source.replace('e531_common_anchor_direction00','e534_strict_common_anchor_direction00').replace('E531_','E534_')
    source=source.replace('e530_common_anchor_pipeline','e533_strict_GPU_read_boundary')
    before="    for b in plan['worker_bindings']:binding_check(b)\n    deadline_check(token,OUT/'STOP.json')"
    after="""    if phase in GPU_POINTS:
        from assets.strict_gpu_input_audit_e533_v1 import install
        split=install(plan,ROOT,c.require)
        for b in split['GPU_startup_binding_checks']:binding_check(b)
        plan=dict(plan,small_inputs=split['GPU_post_small_input_checks'])
    else:
        for b in plan['worker_bindings']:binding_check(b)
    deadline_check(token,OUT/'STOP.json')"""
    assert source.count(before)==1;source=source.replace(before,after,1)
    before="            outcome=owned_phase(phase,nonce);c.require(not outcome['errors'] and outcome['resources_closed'],'Original phase completed and resources closed');completed.append(phase)"
    after="""            if phase in GPU_POINTS:
                for b in plan['parent_integrity_bindings']:binding_check(b)
            outcome=owned_phase(phase,nonce)
            if phase in GPU_POINTS:
                for b in plan['parent_integrity_bindings']:binding_check(b)
            c.require(not outcome['errors'] and outcome['resources_closed'],'Original phase completed and resources closed');completed.append(phase)"""
    assert source.count(before)==1;source=source.replace(before,after,1)
    worker=(ROOT/'assets/execute_e531_common_anchor_direction00_v1.py').read_text('utf8')
    worker=worker.replace('from assets.common_anchor_runtime_e530_v1 import *','from assets.strict_common_anchor_runtime_e533_v1 import *')
    compile(source,RUNTIME,'exec');compile(worker,TARGET,'exec');return source,worker


if __name__=='__main__':
    for path,text in zip((RUNTIME,TARGET),build()):
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    print('Prepared strict read-boundary version; model/JVP functions unchanged')
