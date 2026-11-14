"""Single-attempt CE2 owner with the CLI admission helper explicitly imported.

Preserves the frozen v1 owner and all runtime, budget and scientific rules.
An enabled protocol plus separate bound user authorization are both required.
"""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_ce2_contract import load_candidate as load_contract,protocol_sha,require_start as require_execution_admission
from utils.c010_original_endpoint_driver import require


def run(output,authorization=None,candidate_path=None):
    plan=load_contract(candidate_path);require_execution_admission(plan,authorization)
    from utils.c010_ce2_contract import claim_start
    claim_start(plan,authorization)
    from utils.c010_ce2_owner import owned_stages,finalize
    from utils.c010_es_owned_process import python_command
    plan=load_contract(candidate_path)
    def command(stage,path,sha):
        script=Path(__file__) if stage=='watchdog' else ROOT/'assets/c010_ce2_runtime_v2.py'
        mode='--watchdog' if stage=='watchdog' else '--'+stage
        return python_command(script,[mode,'--token',str(path),'--token-sha',sha,'--protocol',plan['protocol_file']],venv_root=ROOT/'.venv')
    token,life=owned_stages(output,plan,'prospective_run',command,launch_admission=authorization)
    return finalize(output,plan,token,life)


def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--describe',action='store_true');g.add_argument('--run',action='store_true');g.add_argument('--watchdog',action='store_true')
    p.add_argument('--out',type=Path);p.add_argument('--token',type=Path);p.add_argument('--token-sha');p.add_argument('--authorization',type=Path);p.add_argument('--protocol',type=Path);a=p.parse_args()
    plan=load_contract(a.protocol)
    if a.describe:
        print(json.dumps(dict(status='CE2_OWNER_V3_REQUIRES_SEPARATE_SINGLE_ATTEMPT_AUTHORIZATION',
            protocol_sha256=protocol_sha(plan),execution_enabled=plan['execution_enabled'],training_authorized=plan['training_authorized'])));return
    require(plan['execution_enabled'] is plan['execution_ready'] is plan['training_authorized'] is True,'CE2 candidate disabled before authorization or token access')
    if a.run:
        from utils.c010_es_owned_process import file_binding
        run(a.out,None if a.authorization is None else file_binding(a.authorization),a.protocol)
    else:
        from utils.c010_es_owned_process import watchdog,bounded_json
        bounded_json(a.token.parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))


if __name__=='__main__':main()
