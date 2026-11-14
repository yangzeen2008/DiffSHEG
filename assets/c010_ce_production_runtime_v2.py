"""Production C/E worker/scorer v2 with publication-aware live resource scans.

All real modes stop before token reads under the frozen no-training contract.
No flag enables an owner, supplies fixture ports or changes the saved protocol.
"""
from pathlib import Path
import argparse
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_ce_contract import load_contract,protocol_sha,require_execution_admission
from utils.c010_original_endpoint_driver import require


def _child(token_path,token_sha,stage):
    require_execution_admission()  # before token, resources, payloads or models
    from utils.c010_es_owned_process import await_release,WindowsJob
    from utils.c010_ce_live_outputs import LiveResourceGuard
    from utils.c010_ce_production_stages import ProductionPorts,_worker_stage,_scorer_stage
    plan=load_contract();token=await_release(token_path,token_sha,stage)
    require(token['origin']=='prospective_run' and token['comparison_namespace']=='c010_ce_production_v1'
            and token['protocol_sha256']==protocol_sha(plan) and token['limits']==plan['limits'],
            'Only exact admitted C/E production owner handshake')
    job=WindowsJob(token['job_name'],open_existing=True);guard=LiveResourceGuard(token,job);last=[float('-inf')]
    try:
        def check():
            now=time.monotonic()
            require(now<token['worker_deadline'] and not (Path(token['output_dir'])/'STOP').exists(),'C/E original deadline or STOP')
            if now-last[0]>=.25:guard.sample('worker_deadline');last[0]=now
            torch=sys.modules.get('torch')
            if torch is not None and torch.cuda.is_initialized():
                require(torch.cuda.max_memory_allocated()<=plan['limits']['GPU_allocated_bytes']
                        and torch.cuda.max_memory_reserved()<=plan['limits']['GPU_reserved_bytes'],'C/E GPU allocator limits')
        if stage=='worker':
            return _worker_stage(plan,token,ProductionPorts(),check=check,cancelled=lambda:(Path(token['output_dir'])/'STOP').exists())
        return _scorer_stage(plan,token,ProductionPorts(),check=check)
    finally:job.close()


def worker(token_path,token_sha):return _child(token_path,token_sha,'worker')
def scorer(token_path,token_sha):return _child(token_path,token_sha,'scorer')


def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--describe',action='store_true');g.add_argument('--worker',action='store_true');g.add_argument('--scorer',action='store_true')
    p.add_argument('--token',type=Path);p.add_argument('--token-sha');a=p.parse_args()
    if a.describe:
        plan=load_contract();print(json.dumps(dict(status='PRODUCTION_COMPONENT_WIRING_ONLY_NOT_ADMITTED',
            protocol_sha256=protocol_sha(plan),execution_enabled=False,training_authorized=False,model_calls=0,optimizer_updates=0)))
    else:(worker if a.worker else scorer)(a.token,a.token_sha)


if __name__=='__main__':main()
