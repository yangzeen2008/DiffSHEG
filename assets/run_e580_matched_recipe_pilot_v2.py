"""Current entry: original owner starts before launch revalidation/hash/IO; default stays CPU-only."""
import argparse, json, os, subprocess, sys, time, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import run_e580_matched_recipe_pilot_v1 as p
p.PLAN = p.NS+'/paired_pilot_launch_plan_v2.json'
p.SELF = 'assets/run_e580_matched_recipe_pilot_v2.py'


def execute(authorization):
    p.c.framework_free()
    # Authorization syntax is checked before consuming the once-only attempt.
    # All launch validation, source/bank hashes, resources, model work and scoring
    # share the owner below. Preparation receipts remain a prior completed task.
    action = p.read(authorization)
    p.require(action.get('action') == 'START_ONE_E580_MATCHED_RECIPE_TRAINING_PILOT'
        and action.get('human_requested_training') is True and action.get('maximum_attempts') == 1, 'Explicit human one-shot training action')
    start = time.monotonic_ns(); folder = ROOT/p.RUN; folder.mkdir(exist_ok=False)
    token = dict(parent_pid=os.getpid(), nonce=uuid.uuid4().hex, owner_start_ns=start,
        owner_deadline_ns=start+1800*10**9, plan_binding=p.bind(p.PLAN), authorization_binding=p.bind(authorization))
    p.save(folder,'run_consumed_v1.json',token)
    result = dict(status='STOP_INCOMPLETE_OR_UNPAIRED',phases=[],errors=[],training_admitted=False)
    try:
        p.require(action.get('launch_plan_binding') == token['plan_binding'], 'Human action bound to current exact plan')
        p.clock(token,folder/'STOP.json'); p.validate(); p.clock(token,folder/'STOP.json')
        plan = p.read(p.PLAN); env = p.read(plan['environment_binding']['path'])
        p.require(p.available_memory() >= 10<<30, 'Need10GiB available physical host RAM')
        expected_uuid = env['expected_GPU']['CUDA_VISIBLE_DEVICES']
        query = subprocess.run(['nvidia-smi','-i',expected_uuid,'--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],
            capture_output=True,text=True,timeout=10,creationflags=0x08000000,check=True)
        actual_uuid, free_mib = query.stdout.strip().split(',')
        p.require(actual_uuid.strip() == expected_uuid and int(free_mib)*(1<<20) >= 9<<30, 'Original GPU UUID and9GiB free')
        result['training_admitted'] = True
        for phase in ('GPU','CPU'):
            p.clock(token,folder/'STOP.json')
            p.require(token['owner_deadline_ns']-time.monotonic_ns() > (240 if phase == 'GPU' else 60)*10**9, 'Reserve remaining phases/cleanup')
            outcome = p.owned(folder,phase,token,env); result['phases'].append(outcome)
            p.require(not outcome['errors'] and outcome['resources_closed'], 'Phase succeeded and original handles closed')
            process = outcome['owned_cleanup']['popen_close']['original_process']
            from assets.audit_e273_single_real_field_precision_v1 import not_live
            not_live(dict(pid=process['pid'],native_birth_100ns=process['native_create_time_100ns']))
        p.clock(token,folder/'STOP.json'); result['status'] = p.read(p.RUN+'/CPU_score_result_v1.json')['status']
    except BaseException as exc:
        result['errors'].append(dict(type=type(exc).__name__,message=str(exc)))
    result.update(owner_seconds=(time.monotonic_ns()-start)/1e9,launch_revalidation_inside_original_owner=True,
        actual_update_receipt_files=len(list(folder.glob('step_*_v1.json'))),automatic_retry=False)
    p.save(folder,'actual_outcome_v1.json',result); print(json.dumps(result,ensure_ascii=False))
    return not result['errors']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-only',action='store_true')
    parser.add_argument('--execute-with-human-training-authorization')
    parser.add_argument('--guard-worker',nargs=2)
    args = parser.parse_args()
    if args.guard_worker: p.guard_worker(*args.guard_worker)
    elif args.execute_with_human_training_authorization: sys.exit(0 if execute(args.execute_with_human_training_authorization) else 1)
    else: print(json.dumps(p.validate(),ensure_ascii=False))
