"""Read one existing CE2 attempt after its exact owner exits; never launch it.

Waits only within the original owner deadline plus a30-second readback margin.
Produces an independent metadata readback, not scientific producer authentication.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_ce2_contract import load_candidate,protocol_sha,source_checks
from utils.c010_ce2_consumer import audit_completion
from utils.c010_es_owned_process import Identity,bounded_json,file_binding,require


def read(path):
    path=Path(path)
    require(path.is_file() and path.stat().st_size<=8<<20,'Bounded existing JSON required')
    return json.loads(path.read_text(encoding='utf-8'))


def finish(attempt,output,wait=False):
    attempt=Path(attempt).resolve(strict=True)
    require(attempt.parent==ROOT/'logs','Only one direct workspace log attempt')
    run=attempt/'actual_run';token=read(run/'owner_token_v1.json')
    require(Path(token['output_dir']).resolve()==run,'Exact attempt output identity')
    plan=load_candidate(token['protocol_file'])
    require(token['protocol_sha256']==protocol_sha(plan) and token['origin']=='prospective_run','Exact real attempt identity')
    owner=Identity(**token['owner'])
    require(not owner.alive() or wait,'Owner is still live; no premature readback')
    if wait:
        bounded_json(attempt/'post_exit_reader_started_v1.json',dict(
            schema='c010_ce2_post_exit_reader_start_v1',reader_identity=Identity.observe(os.getpid()).__dict__,
            reader_binding=file_binding(__file__),owner_identity=token['owner'],
            protocol_sha256=protocol_sha(plan),readback_wait_deadline_monotonic=token['owner_deadline']+30,
            new_model_calls=0,new_optimizer_updates=0,can_launch_training=False))
    while owner.alive():
        require(time.monotonic()<token['owner_deadline']+30,'Original owner bound exceeded; no extension or termination by reader')
        time.sleep(1)
    output=Path(output).resolve()
    require(attempt in output.parents and not output.exists(),'Exclusive result folder inside the same attempt')
    output.mkdir()
    require(not owner.alive(),'Owner must have exited before finalization is inspected')
    source_checks(plan)
    lifecycle=read(run/'production_lifecycle_v1.json')
    require(lifecycle['protocol_sha256']==protocol_sha(plan) and lifecycle['attempt_nonce']==token['nonce'],
            'Lifecycle protocol and attempt identity')
    worker=read(run/'production_worker_v1.json')
    require(worker['protocol_sha256']==protocol_sha(plan) and worker['attempt_nonce']==token['nonce']
            and worker['origin']=='prospective_run' and worker['counters_kind']=='observed','Real worker identity and counters')
    require(type(worker['actual_model_calls']) is int and 0<=worker['actual_model_calls']<=plan['field_cap']
            and type(worker['actual_optimizer_updates']) is int and 0<=worker['actual_optimizer_updates']<=16,'Actual bounded counters')
    children=[]
    for path in sorted(run.glob('*_release_v1.json')):
        release=read(path)
        require(release['owner']==token['owner'] and release['nonce']==token['nonce'],'Owned child receipt identity')
        alive=Identity(**release['child']).alive()
        children.append(dict(identity=release['child'],stage=release['stage'],alive=alive))
    watcher=read(run/'watchdog_receipt_v1.json')
    require(watcher['owner_identity']==token['owner'],'Watchdog owner identity')
    closed=lifecycle['resources_closed'] is True and lifecycle['remaining_job_PIDs']==[] and all(not c['alive'] for c in children)
    require(closed,'Exact owner lifecycle and dead children required')
    comparison=None;quality={};audit_error=None
    complete=(run/'production_completion_v1.json').exists()
    if complete:
        try:
            terminal,decision=audit_completion(run,plan,'prospective_run')
            comparison=decision['decision']
            quality={k:dict(gate_decision=v['gate_decision'],regression_count=len(v['regressions']))
                     for k,v in decision['recipes'].items()}
        except Exception as exc:audit_error=dict(type=type(exc).__name__,message=str(exc))
    status=('COMPLETE_COMPARISON_METADATA_READBACK_PASS' if complete and audit_error is None else
            'COMPLETE_BUNDLE_READBACK_REJECTED' if complete else 'STOPPED_NO_COMPLETE_COMPARISON')
    names=['owner_token_v1.json','production_worker_v1.json','production_lifecycle_v1.json','watchdog_receipt_v1.json']
    names += [p.name for p in run.glob('*_owner_receipt_v1.json')]
    names += [name for name in ('production_completion_v1.json','production_decision_v1.json','production_bundle_failure_v1.json') if (run/name).exists()]
    result=dict(schema='c010_ce2_post_exit_metadata_readback_v1',status=status,
        attempt=str(attempt),protocol_sha256=protocol_sha(plan),owner_identity_dead=True,children=children,
        resources_closed=closed,watchdog_reason=watcher['reason'],owner_seconds=lifecycle['completed_elapsed'],
        actual_model_calls=worker['actual_model_calls'],actual_optimizer_updates=worker['actual_optimizer_updates'],
        updates_by_recipe=worker['optimizer_updates'],worker_status=worker['status'],worker_failure=worker['failure'],
        lifecycle_failure=lifecycle['failure'],comparison= comparison,per_recipe_quality=quality,readback_error=audit_error,
        completion_published=complete,real_quality_evaluated=complete and audit_error is None,
        new_model_calls_by_reader=0,new_updates_by_reader=0,torch_imported_by_reader='torch' in sys.modules,
        producer_authenticated=False,automatic_retry=False,automatic_extension=False,default_promotion=False,
        queued_actions=[],reader_binding=file_binding(__file__),bindings=[file_binding(run/name) for name in names])
    bounded_json(output/'final_readback_v1.json',result)
    report=('C/E本次运行的退出后读回\n\n'
        f'状态：{status}\n实际场调用：{result["actual_model_calls"]}\n实际参数更新：{result["actual_optimizer_updates"]}\n'
        f'各配方更新：{json.dumps(result["updates_by_recipe"],ensure_ascii=False)}\n资源已回收：{closed}\n'
        f'比较结论：{comparison or "未形成完整比较"}\n'
        f'worker失败：{json.dumps(result["worker_failure"],ensure_ascii=False)}\n'
        f'读回错误：{json.dumps(audit_error,ensure_ascii=False)}\n\n'
        '读回没有新增模型调用或参数更新。没有重试、延长或默认推理晋级；自然度、充分收敛与唯一FM根因未由本次证明。\n')
    with (output/'result_summary_v1.md').open('x',encoding='utf-8') as stream:stream.write(report)
    print(json.dumps({k:result[k] for k in ('status','actual_model_calls','actual_optimizer_updates','comparison','resources_closed')},ensure_ascii=False),flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt',required=True,type=Path);parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    finish(args.attempt,args.out,args.wait)
