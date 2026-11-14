"""Fresh E59 suffix owner; five updates and original fixed quality, disabled by default."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_ce64_e59_resume_v1 as C
from utils.c010_es_owned_process import (bounded_json,file_binding,require,make_token,python_command,
    WindowsJob,Identity,await_release,supervise_stage,watchdog,output_sizes)
from utils.c010_pinned_output_scan_v2 import FastLiveResourceGuard

# Reuse the already accepted owner lifecycle exactly, not old source globals.
_source=ROOT/'assets/run_c010_E32_quality_v2.py'
_node=next(x for x in ast.parse(_source.read_text('utf8')).body if isinstance(x,ast.FunctionDef) and x.name=='owned')
exec(compile(ast.fix_missing_locations(ast.Module(body=[_node],type_ignores=[])),str(_source),'exec'),globals())


def stage(p,path,sha,kind):
    token=await_release(path,sha,kind);C.admit(p,token['launch_scope']);C.sources(p)
    require(token['protocol_sha256']==C.digest(p) and token['limits']==p['limits'],'Exact new shared owner token')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True);guard=FastLiveResourceGuard(token,job);last=[-math.inf];start=time.monotonic()
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Shared absolute deadline/STOP')
        if kind=='scorer':require(now-start<p['limits']['CPU_scoring_seconds'],'Shared CPU scoring bound')
        if now-last[0]>=.25:guard.sample();last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():require(torch.cuda.max_memory_allocated()<=p['limits']['GPU_allocated_bytes'] and torch.cuda.max_memory_reserved()<=p['limits']['GPU_reserved_bytes'],'GPU allocator caps')
    try:
        if kind=='worker':
            from utils.c010_ce64_e59_ports_v1 import generate
            generate(p,token,root,check)
        else:
            from utils.c010_ce64_e59_score_v1 import score
            result=score(p,token,root,check);C.sources(p);check()
            bounded_json(root/'scorer_status_v1.json',dict(status=result['status'],protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],
                AD=0,updates=0,quality_development_label_reads=32))
    finally:job.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group(required=True)
    for name in ('prepare','describe','run','worker','scorer','watchdog'):mode.add_argument('--'+name,action='store_true')
    for name in ('protocol','out','scope','token'):parser.add_argument('--'+name,type=Path)
    parser.add_argument('--token-sha');a=parser.parse_args()
    if a.prepare:
        require(not C.DEFAULT.parent.exists(),'Exclusive new disabled runtime');C.DEFAULT.parent.mkdir(exist_ok=False)
        bounded_json(C.DEFAULT,C.build());C.sources(C.load());print('CE64_RUNTIME_PREPARED_DISABLED_NO_START_SCOPE');return
    p=C.load(a.protocol or C.DEFAULT)
    if a.describe:
        print(json.dumps(dict(status=p['status'],fields=p['field_cap'],updates=p['updates'],flags={k:p[k] for k in C.FLAGS},queued_actions=p['queued_actions'])));return
    require(all(p[k] is True for k in C.FLAGS),'CE64 disabled before reading launch scope or creating output')
    if a.run:
        scope=file_binding(a.scope);C.admit(p,scope);C.sources(p)
        bounded_json(a.scope.with_name(a.scope.name+'.used.json'),dict(scope=scope,protocol_sha256=C.digest(p),automatic_retry=False))
        token=owned(p,a.out,scope);root=Path(token['output_dir']);C.sources(p)
        w=C.read(root/'generation_result_v1.json');r=C.read(root/'CPU_readback_v1.json');s=C.read(root/'scorer_status_v1.json')
        require(w['failure'] is None and w['fields']==62432 and w['updates']==w['AD_completed']==5 and w['absolute_steps']==dict(C=64,E=64),'All new native work returned')
        require(all(x['protocol_sha256']==C.digest(p) and x['attempt_nonce']==token['nonce'] for x in (w,r,s)) and r['worker_binding']==file_binding(root/'generation_result_v1.json'),'Bound new readback/quality identity')
        require(r['development_label_reads']==s['quality_development_label_reads']==32,'Complete independent final32 scoring')
        total,logs=output_sizes(root);require(time.monotonic()<token['owner_deadline'] and total+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'],'Original owner total budget through publication')
        bounded_json(root/'completion_v1.json',dict(status='E59_SUFFIX_AND_CARRIED_C_FIXED32_QUALITY_COMPLETE_NOT_CONVERGENCE',resources_closed=True,
            fields=62432,AD=5,updates=5,carried_C_fields=51488,carried_C_updates=32,prior_E_confirmed_fields=129600,prior_E_updates=27,combined_confirmed_fields_lower_bound=243520,actual_total_fields='UNKNOWN_INTERRUPTED_PREFIX',combined_updates=64,separate_attempts=3,carried_C_branch_binding=p['carried_C']['branch_binding'],quality_development_label_reads=32,training_sufficiency_established=False,independent_confirmation=False,
            automatic_extension=False,queued_actions=[],bindings=[file_binding(root/n) for n in ('generation_result_v1.json','CPU_readback_v1.json','quality_result_v1.json','strength_and_ES_v1.json','lifecycle_v1.json')]))
        print('E59_SUFFIX_AND_CARRIED_C_QUALITY_COMPLETE')
    elif a.worker or a.scorer:stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
    else:
        t=C.read(a.token);C.admit(p,t['launch_scope']);require(t['protocol_sha256']==C.digest(p),'Own continuation watchdog')
        bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))


if __name__=='__main__':main()
