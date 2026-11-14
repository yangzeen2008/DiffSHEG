"""Disabled public C/E production owner. No fixture switch or auto admission."""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_ce_contract import load_contract,protocol_sha,require_execution_admission


def run(output):
    require_execution_admission()  # before mkdir, token reads or process launch
    from utils.c010_ce_production_owner import owned_stages,finalize
    from utils.c010_es_owned_process import python_command
    plan=load_contract()
    def command(stage,path,sha):
        script=Path(__file__) if stage=='watchdog' else ROOT/'assets/c010_ce_production_runtime_v2.py'
        mode='--watchdog' if stage=='watchdog' else '--'+stage
        return python_command(script,[mode,'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    token,life=owned_stages(output,plan,'prospective_run',command)
    return finalize(output,plan,token,life)


def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--describe',action='store_true');g.add_argument('--run',action='store_true');g.add_argument('--watchdog',action='store_true')
    p.add_argument('--out',type=Path);p.add_argument('--token',type=Path);p.add_argument('--token-sha');a=p.parse_args()
    if a.describe:
        plan=load_contract();print(json.dumps(dict(status='PRODUCTION_OWNER_EVALUATOR_BRIDGE_IMPLEMENTED_EXECUTION_DISABLED',
            protocol_sha256=protocol_sha(plan),execution_enabled=False,training_authorized=False)));return
    require_execution_admission()
    if a.run:run(a.out)
    else:
        from utils.c010_es_owned_process import watchdog,bounded_json
        bounded_json(a.token.parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))


if __name__=='__main__':main()
