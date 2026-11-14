"""Independent graph process-boundary lifecycle, disabled until a new scope.

Preserves the failed graph-reset version and all raw results. No automatic
retry, quality start or training. Numerical graph code and one-case caps match.
"""
import argparse
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import measure_c010_decoder_graph_inference_v1 as F
from utils.c010_es_owned_process import bounded_json,file_binding,require,python_command,watchdog,output_sizes
Q=F.Q;B=F.B
DEFAULT=ROOT/'logs/c010_decoder_graph_exit_boundary_v2_20261025/disabled_protocol_v2.json'


def load(path=DEFAULT):
    path=Path(path).resolve();p=Q.read(path);q=Q.load(B.QUALITY)
    require(p['schema']=='c010_decoder_graph_exit_boundary_v2' and p['protocol_file']==str(path),'Explicit separate owned-exit protocol')
    require(p['limits']==F.limits(q) and p['fields']==1600 and p['cases']==1 and p['graphs_cap']==34 and p['warmup_block_forward_cap']==102 and p['graph_replay_cap']==27200,'Unextended original one-case limits')
    require(p['lifecycle_kind']=='synchronized_owned_process_exit_with_graph_leases' and p['training_authorized'] is False and p['AD']==p['updates']==p['optimizer_instances']==p['labels']==0,'No new learning or numerical change')
    require(p['automatic_retry'] is p['automatic_extension'] is p['default_promotion'] is False and type(p['execution_enabled']) is type(p['execution_ready']) is bool,'Typed disabled-by-default bounded runtime')
    require(p['native_library_destructor_fix_claimed'] is p['new_GPU_execution_validated'] is False,'No unobserved lifecycle success claim')
    B.sources(p);return p


def admit(p,b):
    require(p['execution_enabled'] is p['execution_ready'] is True,'New lifecycle disabled before process/token/model work')
    require(b['bytes']<=65536 and file_binding(b['path'])==b,'New exclusive scope after consumed native-exit attempt')
    s=Q.read(b['path']);require(s['source']=='direct_user_message' and s['intent']=='one_U32_decoder_graph_case_with_owned_process_exit_v2' and s['protocol_sha256']==Q.digest(p)
        and s['limits']==p['limits'] and s['allow_retry'] is False,'Exact separate one-case replacement scope')


def worker(p,token,root,check):
    from unittest.mock import patch
    import torch
    from utils import c010_x2_quality_capture_v1 as capture
    from utils.c010_whitened_inference_guard_v4 import from_existing
    from utils.c010_decoder_graph_inference_v1 import DecoderGraphInference
    from utils.c010_graph_owned_exit_v2 import retain_until_owned_exit,exit_owned
    original=capture.restore_real_endpoint;manager=None
    def restore(*a,**kw):
        nonlocal manager
        e,sha=original(*a,**kw);fast=from_existing(e);manager=DecoderGraphInference(fast,check);manager.install()
        bounded_json(root/'executor_variant_v1.json',dict(graph_source=file_binding(F.GRAPH),guard_source=file_binding(F.GUARD),blocks=len(manager.blocks),lifecycle='owned_exit_v2'))
        return fast,sha
    try:
        with patch.object(capture,'restore_real_endpoint',restore):F.BASE_WORKER(p,token,root,check)
        torch.cuda.synchronize();check();manager.executor._guard_fixed(values=True)
        from assets.measure_c010_e095_fixed_risk_v1 import model_hash
        q=Q.load(B.QUALITY);require(model_hash(manager.executor.reference)==model_hash(manager.executor.candidate)==q['parent']['expected_model_state_sha256_from_archive'],'Both full parent state hashes unchanged before exit')
        row=retain_until_owned_exit(manager)
        require(row['captures']==34 and row['warmup_block_forwards']==102 and row['graph_replay_requests']==27200 and all(x['replays']==800 for x in row['block_rows']),'Complete graph schedule before exit')
        bounded_json(root/'decoder_graph_receipt_v1.json',dict(failure=None,manager=row,queued_actions=[]))
        w=Q.read(root/'worker_result_v1.json');require(w['failure'] is None and w['fields']==1600,'Complete original worker capture before exit')
        B.sources(p);torch.cuda.synchronize();check()
        bounded_json(root/'worker_exit_ready_v2.json',dict(status='OWNED_GRAPH_WORKER_READY_TO_EXIT_NO_DESTRUCTOR_RELEASE',protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'],
            worker_binding=file_binding(root/'worker_result_v1.json'),graph_receipt_binding=file_binding(root/'decoder_graph_receipt_v1.json'),parent_hashes_verified=True,all_work_synchronized=True,queued_actions=[]))
    except BaseException as exc:
        bounded_json(root/'worker_exit_failure_v2.json',dict(protocol_sha256=Q.digest(p),attempt_nonce=token['nonce'],failure=dict(type=type(exc).__name__,message=str(exc)),queued_actions=[]))
        exit_owned(token,root,2,read=Q.read)
    exit_owned(token,root,0,read=Q.read)


def scorer(p,token,root,check):
    require('torch' not in sys.modules,'Independent CPU reader after exact worker exit')
    ready=Q.read(root/'worker_exit_ready_v2.json');require(ready['worker_binding']==file_binding(root/'worker_result_v1.json')
        and ready['graph_receipt_binding']==file_binding(root/'decoder_graph_receipt_v1.json') and ready['all_work_synchronized'] and ready['parent_hashes_verified'],'Exact durable synchronized pre-exit receipts')
    F.scorer(p,token,root,check)


def stage(p,path,sha,kind):
    from unittest.mock import patch
    with patch.object(B,'admit',admit),patch.object(B,'worker',worker),patch.object(B,'scorer',scorer):B.stage(p,path,sha,kind)


def run(p,output,scope):
    admit(p,scope);B.sources(p);path=Path(scope['path']);bounded_json(path.with_name(path.name+'.used.json'),dict(protocol_sha256=Q.digest(p),scope=scope,automatic_retry=False))
    def command(mode,path,sha):return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    token=B.OWN.owned_pair(p,output,command,extra_token=dict(launch_scope=scope));root=Path(token['output_dir']);B.sources(p)
    w=Q.read(root/'worker_result_v1.json');r=Q.read(root/'CPU_readback_v1.json');require(r['worker_binding']==file_binding(root/'worker_result_v1.json'),'Exact independent raw readback')
    c=dict(schema='c010_decoder_graph_exit_completion_v2',status='OWNED_EXIT_V2_RAW_CASE_PARITY_PASS_NOT_QUALITY' if r['all_bitwise_equal'] else 'OWNED_EXIT_V2_RAW_PARITY_STOP',
        fields=1600,AD=0,updates=0,resources_closed=True,quality_evaluated=False,default_promotion=False,capture_seconds=w['capture_seconds'],
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','decoder_graph_receipt_v1.json','worker_exit_ready_v2.json','lifecycle_v1.json')],queued_actions=[])
    total,logs=output_sizes(root);require(total+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'] and time.monotonic()<token['owner_deadline'],'Replacement final publication budget')
    bounded_json(root/'completion_v2.json',c);print(dict(status=c['status'],capture_seconds=c['capture_seconds']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for n in ('run','worker','scorer','watchdog'):g.add_argument('--'+n,action='store_true')
    for n in ('protocol','scope','out','token'):parser.add_argument('--'+n,type=Path)
    parser.add_argument('--token-sha');a=parser.parse_args();p=load(DEFAULT if a.protocol is None else a.protocol)
    require(p['execution_enabled'] is p['execution_ready'] is True,'Replacement lifecycle disabled')
    if a.run:run(p,a.out,file_binding(a.scope))
    elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
    else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
