"""Independent single inference owner, using existing Job/handshake lifecycle."""
import argparse
import ast
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_frozen_field_quality_v1 as C
from utils.c010_es_owned_process import (bounded_json,file_binding,require,make_token,python_command,
    WindowsJob,Identity,await_release,supervise_stage,watchdog,output_sizes)
from utils.c010_pinned_output_scan_v2 import FastLiveResourceGuard as BaseGuard


class FastLiveResourceGuard(BaseGuard):
    def sample(self,deadline_kind='worker_deadline'):
        value=super().sample(deadline_kind)
        root=Path(self.token['output_dir'])
        for i in range(16):
            start=root/f'case_{i:02d}_started.json'
            if start.exists() and not (root/f'case_{i:02d}_completed.json').exists():
                d=C.read(start)
                require(d['index']==i and d['attempt_nonce']==self.token['nonce']
                    and d['protocol_sha256']==self.token['protocol_sha256'],'Owned case timer identity')
                require(time.monotonic()<min(d['deadline'],self.token['worker_deadline']),'Independent owner per-case deadline')
        return value


# Reuse accepted ownership/release/watchdog/cleanup body byte-for-byte in this
# module namespace. No old module/global/runner is patched or invoked.
_tree=ast.parse((ROOT/'assets/run_c010_E32_quality_v2.py').read_text('utf8'))
_owned=copy.deepcopy(next(n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name=='owned'))
exec(compile(ast.fix_missing_locations(ast.Module(body=[_owned],type_ignores=[])),
    '<accepted_owned_lifecycle_new_three_track_namespace>','exec'),globals())


def stage(p,path,sha,kind):
    token=await_release(path,sha,kind);C.admit(p,token['launch_scope']);C.sources(p)
    require(token['protocol_sha256']==C.digest(p) and token['protocol_file']==p['protocol_file'] and token['limits']==p['limits'],'Exact new quality-only token')
    root=Path(token['output_dir']);job=WindowsJob(token['job_name'],open_existing=True)
    guard=FastLiveResourceGuard(token,job);start=time.monotonic();last=[-math.inf]
    def check():
        now=time.monotonic();require(now<token['worker_deadline'] and not (root/'STOP').exists(),'Shared inference deadline/STOP')
        if kind=='scorer':require(now-start<C.LIMITS['CPU_scoring_seconds'],'Bounded CPU scoring')
        if now-last[0]>=.25:guard.sample();last[0]=now
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated()<=C.LIMITS['GPU_allocated_bytes']
                and torch.cuda.max_memory_reserved()<=C.LIMITS['GPU_reserved_bytes'],'GPU allocation/reservation cap')
    try:
        if kind=='worker':C.generate(p,token,root,check)
        else:C.score(p,token,root,check)
    finally:job.close()


def main():
    parser=argparse.ArgumentParser();mode=parser.add_mutually_exclusive_group(required=True)
    for k in ('prepare','run','worker','scorer','watchdog'):mode.add_argument('--'+k,action='store_true')
    parser.add_argument('--protocol',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--scope',type=Path)
    parser.add_argument('--token',type=Path);parser.add_argument('--token-sha');args=parser.parse_args()
    if args.prepare:
        C.DEFAULT.parent.mkdir(exist_ok=True);p=C.build();bounded_json(C.DEFAULT,p);C.load();C.sources(p)
        print(json.dumps(dict(status='FROZEN_THREE_TRACK_REAL_RUNTIME_PREPARED_DISABLED',fields=0,updates=0)));return
    p=C.load(C.DEFAULT if args.protocol is None else args.protocol)
    require(all(p[k] for k in C.FLAGS),'Disabled before any model, scope, output or label access')
    if args.worker or args.scorer:stage(p,args.token,args.token_sha,'worker' if args.worker else 'scorer')
    elif args.watchdog:
        t=C.read(args.token);C.admit(p,t['launch_scope']);require(t['protocol_sha256']==C.digest(p),'Exact watchdog scope')
        bounded_json(args.token.parent/'watchdog_receipt_v1.json',watchdog(args.token,args.token_sha))
    else:
        scope=file_binding(args.scope);C.admit(p,scope);C.sources(p)
        bounded_json(args.scope.with_name(args.scope.name+'.used.json'),dict(protocol_sha256=C.digest(p),scope=scope,automatic_retry=False))
        token=owned(p,args.output,scope);root=Path(token['output_dir']);C.sources(p)
        w=C.read(root/'generation_result_v1.json');q=C.read(root/'quality_result_v1.json');cpu=C.read(root/'scorer_status_v1.json')
        require(w['failure'] is None and w['completed_case_fields']==38400 and cpu['labels']==q['development_label_reads']==16,'Complete generation and CPU score')
        require(all(x['protocol_sha256']==C.digest(p) and x['attempt_nonce']==token['nonce'] for x in (w,q,cpu)),'Final one-attempt provenance')
        bounded_json(root/'completion_v1.json',dict(status='ONE_FROZEN_THREE_TRACK_INFERENCE_COMPLETE_NOT_DEFAULT_PROMOTION',
            protocol_sha256=C.digest(p),attempt_nonce=token['nonce'],actual_fields=38400,labels=16,AD=0,updates=0,
            optimizer_instances=0,resources_closed=True,default_changed=False,training_authorized=False,queued_actions=[],
            bindings=[file_binding(root/n) for n in ('generation_result_v1.json','quality_result_v1.json','scorer_status_v1.json','lifecycle_v1.json')]))
        print(json.dumps(dict(status='COMPLETE',composite_gate=q['comparisons']['composite_vs_E9']['gate'],fields=38400,updates=0)))


if __name__=='__main__':main()
