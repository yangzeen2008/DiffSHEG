"""CPU dependency import compatibility only; no archived neural/model import."""
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'logs/c010_C7_dependency_import_CPU_20261107_v1'


def main():
    OUT.mkdir(exist_ok=False)
    from assets.c010_owned_dependency_io_v1 import OwnedDependencyIO
    policy=OwnedDependencyIO(OUT); policy.install()
    denied=[]
    def guard(event,args):
        if event.startswith(('subprocess.','os.system')):
            denied.append(dict(event=event,executable=str(args[0])))
            # Match the dependency's documented OSError fallback without ever
            # allowing CreateProcess. RuntimeError bypassed its narrow catch.
            raise PermissionError('No dependency subprocess is allowed in this CPU diagnostic')
    sys.addaudithook(guard)
    result=dict(status='DEPENDENCY_IMPORT_RUNNING',model_calls=0,VJPs=0,updates=0,
                real_graph_retried=False,actual_subprocesses_created=0,execution_ready=False)
    try:
        import mmcv
        import torch
        assert not torch.cuda.is_initialized()
        assert not any(n.split('.')[0] in ('models','trainers','datasets') for n in sys.modules)
        assert denied and all(row['event']=='subprocess.Popen' for row in denied)
        result.update(status='C7_DEPENDENCY_IMPORT_CPU_PASS_ALL_SUBPROCESS_PROBES_DENIED',
                      mmcv_version=mmcv.__version__,torch_version=torch.__version__,
                      CUDA_initialized=False,denied_probes=denied,payload_reads=policy.payload_opens)
        assert not result['payload_reads']
    except BaseException as exc:
        result.update(status='DEPENDENCY_IMPORT_STOP',error_type=type(exc).__name__,error=str(exc),denied_probes=denied)
        raise
    finally:
        with (OUT/'result_v1.json').open('x',encoding='utf-8') as stream:
            json.dump(result,stream,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__': main()
