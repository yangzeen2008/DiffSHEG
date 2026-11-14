"""CPU-only schedule proof and disabled template; never calls the GPU runner."""
import ast
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding
from assets import run_c010_forearm_range_parameter_v5 as R


def main():
    engine=ROOT/'utils/c010_arm_dual_executor.py'
    tree=ast.parse(engine.read_text(encoding='utf-8'))
    budget=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='budget')
    limits=[n for n in ast.walk(budget) if isinstance(n,ast.Compare) and len(n.ops)==1
            and isinstance(n.ops[0],ast.Lt) and isinstance(n.comparators[0],ast.Constant)
            and n.comparators[0].value==3200]
    require(len(limits)==1,'Original per-chain3200 guard exists unchanged')
    flat=[x for c in R.CHAINS for x in c['observables']]
    require(flat==list(R.OBS) and len(set(flat))==5,'Complete disjoint ordered five derivative reads')
    costs=[1600+800*len(c['observables']) for c in R.CHAINS]
    require(costs==[3200,3200,2400] and all(c['field_cap']==cost<=3200 for c,cost in zip(R.CHAINS,costs))
            and sum(costs)==8800,'Three legal chains and explicit increased total cost')
    paths=[Path(__file__),Path(R.__file__),ROOT/'utils/c010_forearm_range_split_worker_v1.py',engine,
        ROOT/'utils/c010_whitened_arm_executor_v3.py',R.FAILED/'native_exit_audit_v1.json']
    for p in paths:
        if p.suffix=='.py':compile(p.read_text(encoding='utf-8'),str(p),'exec')
    require('torch' not in sys.modules,'Preparation imports no Torch/model')
    R.DEFAULT.parent.mkdir(exist_ok=False)
    bounded_json(R.PREPARATION,dict(status='SPLIT_SCHEDULE_CPU_STATIC_PREPARATION_PASS_NOT_REAL_EXECUTION',
        chains=R.CHAINS,chain_costs=costs,original_per_chain_cap=3200,total_fields=8800,
        generation_fields=4800,rematerialization_fields=4000,model_VJPs=5,
        previous_scope_fields=5600,previous_scope_not_extended=True,per_chain_seconds=600,
        proposed_worker_seconds=900,proposed_watchdog_seconds=960,proposed_owner_seconds=1020,
        schedule_and_syntax_only=True,persistence_and_multi_chain_runtime_not_yet_executed=True,
        new_model_calls=0,new_label_payload_reads=0,updates=0,source_bindings=[file_binding(p) for p in paths]))
    p=R.build(R.DEFAULT)
    require(json.loads(json.dumps(p))==p,'New protocol JSON stable before freezing')
    bounded_json(R.DEFAULT,p);require(R.load()==p and not any(p[k] for k in R.FLAGS),'Frozen disabled split template')
    print(json.dumps(dict(status='PREPARED_DISABLED_NOT_EXECUTED',chain_fields=costs,total_fields=8800,updates=0)))


if __name__=='__main__':main()
