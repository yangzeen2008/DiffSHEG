"""Sealed handoff around the original owned worker/scorer bodies. Disabled.

No bypass for the standing no-training protocol. Model-free end-to-end tests
use their own child entrypoint and synthetic namespace, not these worker modes.
"""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_es_owned_runtime_v1 as prior
from utils.c010_es_control_driver import PROTOCOL_SHA256, load_protocol, RECIPES, require
from utils.c010_es_owned_process import (await_release, watchdog, bounded_json, file_binding, python_command)
from utils.c010_es_sealed_attempt import (PROOF_FIELDS, owned_lifecycle, seal_stage,
    validate_worker, read_stage, finalize)


def stage_body(plan,token,stage):
    root = Path(token['output_dir'])
    outputs,inputs,proof = {},{},{}
    error = None
    try:
        if stage == 'worker':
            prior.worker_body(plan,token)
            worker = json.loads((root/'worker_result_v1.json').read_text('utf8'))
            require(worker['status'] == 'GPU_STAGE_COMPLETE' and worker['failure'] is None,
                    'Underlying worker incomplete')
            proof = {k:True for k in PROOF_FIELDS}
            proof['parent_parameters_and_buffers_unchanged'] = worker['parent_parameters_and_buffers_unchanged']
            proof['shared_zero_bank_identity_verified'] = (worker['initializations'][RECIPES[0]]['head_sha256']
                == worker['initializations'][RECIPES[1]]['head_sha256'])
            proof['observed_field_calls'] = worker['actual_full_field_calls_including_recompute']
            proof['observed_optimizer_updates'] = sum(worker['optimizer_updates'].values())
        else:
            worker_seal,worker,index = validate_worker(root,plan,token,'prospective_run')
            inputs = {name:worker_seal['outputs'][name] for name in ('worker_result','capture_index')}
            inputs['worker_seal'] = file_binding(root/'worker_seal_v1.json')
            prior.scorer_body(plan,token)
    except BaseException as exc:
        error = dict(type=type(exc).__name__,message=str(exc))
        raise
    finally:
        names = ({'worker_result':'worker_result_v1.json','capture_index':'captures_v1.json',
                  'field_trace':'actual_fields_v1.jsonl','label_trace':'label_reads_v1.jsonl'}
                 if stage == 'worker' else {'metrics':'paired_metrics_v1.json'})
        for key,name in names.items():
            if (root/name).exists(): outputs[key] = root/name
        if stage == 'worker' and error and (root/'worker_result_v1.json').exists():
            partial = json.loads((root/'worker_result_v1.json').read_text('utf8'))
            proof.update(observed_field_calls=partial.get('actual_full_field_calls_including_recompute',0),
                         observed_optimizer_updates=sum(partial.get('optimizer_updates',{}).values()))
        seal_stage(root,plan,token,stage,'prospective_run',outputs,
                   complete=error is None,proof=proof,inputs=inputs,error=error)


def run(output):
    plan = prior.enabled_plan()  # rejects before mkdir/spawn/payload access
    def command(stage,path,sha):
        return python_command(Path(__file__),['--'+stage,'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    def after_stage(stage,root,token):
        if stage == 'worker': validate_worker(root,plan,token,'prospective_run')
        else: read_stage(root,plan,token,'scorer','prospective_run')
    token,lifecycle = owned_lifecycle(output,plan,'prospective_run',command,after_stage=after_stage)
    return finalize(output,plan,token,lifecycle,'prospective_run')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    for name in ('describe','run','worker','scorer','watchdog'): g.add_argument('--'+name,action='store_true')
    p.add_argument('--out',type=Path); p.add_argument('--token',type=Path); p.add_argument('--token-sha')
    a = p.parse_args()
    if a.describe:
        plan = load_protocol()
        print(json.dumps(dict(status='SEALED_OWNED_RUNTIME_IMPLEMENTED_EXECUTION_DISABLED',
            protocol_sha256=PROTOCOL_SHA256,execution_enabled=plan['execution_enabled'],model_calls=0,optimizer_updates=0)))
        return
    plan = prior.enabled_plan()
    if a.run:
        require(a.out is not None,'Exclusive output required');run(a.out)
    elif a.watchdog:
        bounded_json(a.token.parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
    else:
        stage = 'worker' if a.worker else 'scorer'
        token = await_release(a.token,a.token_sha,stage)
        require(token['protocol_sha256'] == PROTOCOL_SHA256,'Bound current protocol required')
        stage_body(plan,token,stage)


if __name__ == '__main__': main()
