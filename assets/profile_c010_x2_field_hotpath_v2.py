"""Separate32-field profiling admission with measured inference-only memory budget.

The original quality9GiB floor and v1 source remain immutable. This version
binds the actual full-case allocator peaks; no training or quality is admitted.
"""
import argparse
import copy
import datetime
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import profile_c010_x2_field_hotpath_v1 as H
from utils.c010_es_owned_process import bounded_json,file_binding,require,python_command,watchdog,output_sizes
Q=H.Q
MEMORY=H.PROFILE.parent/'worker_result_v1.json'


def limits(q):
    value=copy.deepcopy(q['limits'])
    value.update(owner_seconds=120,worker_seconds=90,watchdog_seconds=105,CPU_scoring_seconds=20,
        output_bytes=8<<20,log_bytes=4<<20,minimum_free_GPU_bytes=8<<30,GPU_allocated_bytes=2<<30,GPU_reserved_bytes=3<<30)
    return value


def load(path):
    path=Path(path).resolve();p=Q.read(path);q=Q.load(H.B.QUALITY)
    require(p['schema']=='c010_x2_field_hotpath_v2' and p['protocol_file']==str(path),'Separate measured memory profile version')
    require(p['limits']==limits(q) and p['fields']==32 and p['training_authorized'] is False
        and p['AD']==p['updates']==p['optimizer_instances']==p['labels']==0,'Exact smaller memory/field profile limits')
    require(p['automatic_retry'] is p['automatic_extension'] is False,'No profile retry or extension')
    require(p['full_case_profile_binding']==file_binding(H.PROFILE) and Q.read(H.PROFILE)['status']=='PROFILE_RAW_ARRAY_BITWISE_PARITY_PASS'
        and p['memory_evidence_binding']==file_binding(MEMORY),'Measured actual same-endpoint memory precedent')
    w=Q.read(MEMORY)
    require(w['failure'] is None and w['fields']==1600 and w['peak_GPU_allocated_bytes']<2<<30
        and w['peak_GPU_reserved_bytes']<3<<30 and w['updates']==w['AD']==0,'Observed full-case peak fits tighter allocator caps')
    require(p['original_quality_limits']==q['limits'] and p['original_quality_GPU_floor_unchanged'] is True,'Original quality budgets remain unchanged')
    H.B.sources(p);return p


def prepare():
    import psutil
    q=Q.load(H.B.QUALITY);Q.sources(q);Q.validate_bound_learning(q);l=limits(q)
    free=int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=10).stdout.strip())*(1<<20)
    available=psutil.virtual_memory().available;disk=psutil.disk_usage(str(ROOT)).free
    require(free>=l['minimum_free_GPU_bytes'] and available>=l['minimum_available_host_bytes'] and disk>=l['minimum_free_output_disk_bytes'],'Measured small profile startup floors')
    root=ROOT/'logs'/('c010_x2_field_hotpath_v2_real_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'));root.mkdir(exist_ok=False)
    path=root/'profile_protocol_v2.json'
    p=dict(schema='c010_x2_field_hotpath_v2',protocol_file=str(path),fields=32,AD=0,updates=0,optimizer_instances=0,labels=0,training_authorized=False,limits=l,
        full_case_profile_binding=file_binding(H.PROFILE),memory_evidence_binding=file_binding(MEMORY),original_quality_limits=q['limits'],original_quality_GPU_floor_unchanged=True,
        source_bindings=list({b['path']:b for b in q['source_bindings']+[file_binding(H.B.__file__),file_binding(H.__file__),file_binding(__file__),file_binding(H.B.QUALITY),file_binding(H.PROFILE),file_binding(MEMORY)]}.values()),
        automatic_retry=False,automatic_extension=False,queued_actions=[])
    bounded_json(path,p);load(path)
    bounded_json(root/'prelaunch_resources_v1.json',dict(free_GPU_bytes=free,available_host_bytes=available,free_disk_bytes=disk,limits=l))
    bounded_json(root/'single_profile_scope_v2.json',dict(source='direct_user_message',user_instruction='继续推进',accepted_context='Continue one32-field hotpath profiling using observed same-endpoint memory peaks; separate smaller resource protocol, no training or quality',intent='one_32_field_CPU_hotpath_profile_no_learning_or_quality',protocol_sha256=Q.digest(p),limits=l,allow_retry=False))
    print(dict(root=str(root)),flush=True);return root


def run(p,output,scope):
    H.admit(p,scope);H.B.sources(p);path=Path(scope['path']);bounded_json(path.with_name(path.name+'.used.json'),dict(protocol_sha256=Q.digest(p),scope=scope,automatic_retry=False))
    def command(mode,path,sha):return python_command(__file__,['--'+mode,'--protocol',p['protocol_file'],'--token',str(path),'--token-sha',sha],venv_root=ROOT/'.venv')
    token=H.B.OWN.owned_pair(p,output,command,extra_token=dict(launch_scope=scope));root=Path(token['output_dir']);H.B.sources(p)
    w=Q.read(root/'worker_result_v1.json');r=Q.read(root/'CPU_readback_v1.json');require(r['worker_binding']==file_binding(root/'worker_result_v1.json'),'Exact independent profile reader')
    c=dict(schema='c010_x2_field_hotpath_completion_v2',status=r['status'],fields=32,updates=0,AD=0,resources_closed=True,quality_evaluated=False,original_quality_GPU_floor_unchanged=True,
        bindings=[file_binding(root/n) for n in ('worker_result_v1.json','CPU_readback_v1.json','lifecycle_v1.json')],queued_actions=[])
    total,logs=output_sizes(root);require(total+(1<<16)<p['limits']['output_bytes'] and logs<p['limits']['log_bytes'] and time.monotonic()<token['owner_deadline'],'Bounded profile publication')
    bounded_json(root/'completion_v2.json',c);print(dict(status=c['status'],elapsed_seconds=w['elapsed_seconds'],top_self=w['profile_rows'][:18]),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for n in ('prepare','run','worker','scorer','watchdog'):g.add_argument('--'+n,action='store_true')
    for n in ('protocol','scope','out','token'):parser.add_argument('--'+n,type=Path)
    parser.add_argument('--token-sha');a=parser.parse_args()
    if a.prepare:prepare()
    else:
        p=load(a.protocol)
        if a.run:run(p,a.out,file_binding(a.scope))
        elif a.worker or a.scorer:H.stage(p,a.token,a.token_sha,'worker' if a.worker else 'scorer')
        else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
