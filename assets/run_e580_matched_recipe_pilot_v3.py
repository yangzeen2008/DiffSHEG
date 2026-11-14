"""Repaired one-shot entry; default is CPU validation, no automatic retry."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v2 as previous
p=previous.p
p.RUN='logs/e580_matched_recipe_pilot_retry1_20261020'
p.PLAN=p.NS+'/paired_pilot_launch_plan_v3.json'
p.SELF='assets/run_e580_matched_recipe_pilot_v3.py'
from assets.e580_paired_recipe_owned_v2 import owned
p.owned=owned

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-only',action='store_true')
    parser.add_argument('--execute-with-human-training-authorization')
    parser.add_argument('--guard-worker',nargs=2)
    args=parser.parse_args()
    if args.guard_worker:p.guard_worker(*args.guard_worker)
    elif args.execute_with_human_training_authorization:sys.exit(0 if previous.execute(args.execute_with_human_training_authorization) else 1)
    else:print(json.dumps(p.validate(),ensure_ascii=False))
