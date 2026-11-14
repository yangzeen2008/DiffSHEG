"""CPU scorer/JSON consumer only; a current registered grant is mandatory."""
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets.c010_antithetic_full_evaluation_scope_v1 import EvaluationContext, current_score_job, require
from assets import c010_saved_endpoint_evaluation_runtime_v1 as R


def child_main():
    require(sys.argv[1:]==['--child'] and os.environ.get('C010_TRAINING_NONCE')
        and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Only CPU transport from current evaluation worker')
    identity=R.current_identity()
    sys.stdout.buffer.write(R.PREFIX+json.dumps(dict(kind='HELLO',**identity)).encode()+b'\n')
    sys.stdout.buffer.flush()
    raw=sys.stdin.buffer.readline(R.MIB+1)
    require(len(raw)<=R.MIB and raw.endswith(b'\n'),'Bounded current evaluation CPU grant')
    grant=json.loads(raw)
    require(grant['role'] in ('physical_scorer','decision_consumer'),'CPU entry cannot run a model or training')
    context=EvaluationContext(grant);context.install_io()
    import runpy
    if context.role=='physical_scorer':
        job=grant['job'];name=current_score_job(context.root,job)
        require(grant['assigned_metric']==name,'Exact assigned physical metric packet')
        producer=R.checked(grant['backend_spec']['metric_producer'])
        sys.argv=[str(producer),'--bundle',str(R.checked(job['bundle'])),'--metadata',str(R.checked(job['metadata'])),
            '--out',str(context.root/'metrics'/(name+'.json'))]
        runpy.run_path(str(producer),run_name='__main__')
    else:
        consumer=R.checked(grant['backend_spec']['quality_consumer'])
        sys.argv=[str(consumer),'--root',str(context.root)]
        runpy.run_path(str(consumer),run_name='__main__')


if __name__=='__main__':child_main()
