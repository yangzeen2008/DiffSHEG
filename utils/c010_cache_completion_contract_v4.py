"""Explicit multi-attempt evidence: 31 immutable captures plus one new case.

JSON/file verification only. Original single-attempt protocols stay immutable.
"""
from pathlib import Path
from utils import c010_isolated_quality_resource_contract_v3 as SOURCE
from utils import c010_isolated_quality_contract_v1 as CASE
from utils import c010_x2_quality_contract_v1 as Q
from utils.c010_es_owned_process import file_binding, require, Identity

ROOT=SOURCE.ROOT
OLD=ROOT/'logs/c010_isolated_quality_resource_v3_real_20261025T120658Z'
DESIGN=OLD/'disabled_cache_completion_design_v4.json'
DEFAULT=ROOT/'logs/c010_cache_completion_v4_20261025/disabled_protocol_v4.json'
read=Q.read;digest=Q.digest;sources=Q.sources


def bound(binding):
    require(file_binding(binding['path'])==binding,'Exact immutable evidence bytes: '+binding['path'])
    return read(binding['path'])


def load(path=DEFAULT):
    path=Path(path).resolve();p=read(path);d=bound(p['cache_design_binding'])
    require(p['schema']=='c010_cache_completion_protocol_v4' and p['protocol_file']==str(path),'Dedicated cache completion protocol')
    require(p['cache_design_binding']==file_binding(DESIGN) and p['old_protocol_binding']==d['source_attempt_binding']
        and p['reuse_audit_binding']==d['stopped_audit_binding'],'Only the fixed31 source attempt')
    base=SOURCE.load(p['old_protocol_binding']['path']);bound(p['old_protocol_binding'])
    excluded={'schema','protocol_file','execution_enabled','execution_ready','limits','field_cap','source_bindings'}
    require(all(p[k]==v for k,v in base.items() if k not in excluded),'Identical tasks, endpoints, numerical and scoring rules')
    limits=dict(base['limits']);limits.update(worker_seconds=480,watchdog_seconds=540,owner_seconds=600)
    require(p['limits']==limits and p['field_cap']==1600 and p['new_case_indices']==[31]
        and p['reused_case_indices']==list(range(31)) and p['combined_evidence_fields']==51200,'One new1600 field case, same original32 evidence')
    require(p['case_worker_seconds']==330 and all(type(p[k]) is bool for k in Q.FLAGS)
        and p['training_authorized'] is p['automatic_retry'] is p['automatic_extension'] is p['default_promotion'] is False,'Disabled unless independently scoped; no training or retries')
    sources(p);return p


def admit(p,b):
    require(p['execution_enabled'] is p['execution_ready'] is True,'Cache completion disabled before any process or label reader')
    require(type(b) is dict and b['bytes']<=65536,'Bound single cache completion scope')
    a=bound(b)
    require(a['schema']=='c010_cache_completion_start_v4' and a['source']=='direct_user_message' and bool(a['user_instruction'])
        and a['intent']=='one_missing_case31_then_original32_score' and a['protocol_sha256']==digest(p)
        and a['new_case_indices']==[31] and a['fields']==1600 and a['reused_fields']==49600
        and a['AD']==a['updates']==0 and a['limits']==p['limits'] and a['allow_retry'] is a['allow_extension'] is False,'Independent one-case zero-update budget, never old scope reuse')


def cached(p):
    d=bound(p['cache_design_binding']);audit=bound(p['reuse_audit_binding'])
    require(p['reuse_audit_binding']==d['stopped_audit_binding'] and p['old_protocol_binding']==d['source_attempt_binding'],'No substituted cache origin')
    old=SOURCE.load(p['old_protocol_binding']['path']);bound(p['old_protocol_binding'])
    root=Path(p['old_protocol_binding']['path']).parent/'actual_run';t=read(root/'owner_token_v1.json');life=bound(audit['lifecycle_binding'])
    require(audit['status']=='GLOBAL100MIN_STOP_31_CASES_QUALITY_NOT_EVALUATED' and audit['completed_cases']==31
        and audit['completed_fields']==49600 and audit['development_label_payload_reads']==0 and audit['scorer_started'] is False
        and audit['resources_closed'] is True and life['resources_closed'] is True and life['completed_cases']==31
        and life['scorer_started'] is False and life['development_label_payload_reads']==0
        and not Identity(**t['owner']).alive(),'Only stopped, label-free, immutable31 source')
    require(audit['protocol_binding']==p['old_protocol_binding'] and audit['lifecycle_binding']==file_binding(root/'lifecycle_v1.json')
        and life['protocol_sha256']==t['protocol_sha256']==digest(old) and life['attempt_nonce']==t['nonce'],'Exact historical attempt')
    rows=[];proofs=[]
    for i in range(31):
        capture,proof,_=SOURCE.check_case_exit(old,t,i)
        require(proof==audit['case_proofs'][i],'Cached normal-exit proof agrees with fixed audit')
        Q.case_check(p,capture)  # same endpoints, seed, conditioning, masks and counts
        rows.append(capture);proofs.append(proof)
    require(len(audit['case_proofs'])==31 and [x['index'] for x in proofs]==list(range(31))
        and len({x['case_nonce'] for x in proofs})==31 and len({(x['child']['pid'],x['child']['created']) for x in proofs})==31,'Unique original31; no missing or extra cached case')
    return rows,proofs,t


def case_token(p,parent,index,nonce,now):
    require(type(index) is int and index==31,'Only missing case31 can run')
    return CASE.case_token(p,parent,index,nonce,now)


def check_case_token(p,child,parent):
    require(type(child['case_index']) is int and child['case_index']==31,'No regenerated cached cases')
    CASE.check_case_token(p,child,parent)


def check_case_exit(p,parent,index):
    require(type(index) is int and index==31,'Only newly generated case31')
    return CASE.check_case_exit(p,parent,index)


def evidence(p,parent,root):
    root=Path(root).resolve()
    require(root==Path(parent['output_dir']).resolve() and parent['protocol_sha256']==digest(p)
        and parent['protocol_file']==p['protocol_file'] and parent['limits']==p['limits'],'Exact independent new owner')
    admit(p,parent['launch_scope']);rows,proofs,old=cached(p)
    require(parent['nonce']!=old['nonce'] and parent['owner']!=old['owner'] and parent['job_name']!=old['job_name'],'Never revive old owner, Job or time origin')
    row,proof,w=check_case_exit(p,parent,31)
    require(proof['case_nonce'] not in {x['case_nonce'] for x in proofs}
        and (proof['child']['pid'],proof['child']['created']) not in {(x['child']['pid'],x['child']['created']) for x in proofs},'New case has distinct process and nonce')
    rows.append(row)
    origins=[dict(index=i,protocol_binding=p['old_protocol_binding'],attempt_nonce=old['nonce'],proof=proofs[i]) for i in range(31)]
    origins.append(dict(index=31,protocol_binding=file_binding(p['protocol_file']),attempt_nonce=parent['nonce'],proof=proof))
    index=dict(schema='c010_multi_origin_capture_index_v4',origin='prospective_multi_attempt',protocol_sha256=digest(p),attempt_nonce=parent['nonce'],cases=rows,origins=origins)
    generation=dict(schema='c010_cache_completion_generation_v4',protocol_sha256=digest(p),attempt_nonce=parent['nonce'],failure=None,
        new_cases=1,reused_cases=31,new_fields=w['fields'],reused_fields=49600,combined_evidence_fields=51200,AD=0,updates=0,label_payload_reads=0,
        new_graph_captures=34,new_warmup_block_forwards=102,new_graph_replays=27200,all_states_unchanged=True,queued_actions=[])
    return index,generation


def index_check(p,index,generation,root,nonce):
    parent=read(Path(root)/'owner_token_v1.json')
    require(parent['nonce']==nonce,'Scorer identity cannot be substituted')
    expected=evidence(p,parent,root)
    require((index,generation)==expected,'All32 exact multi-origin captures and normal exits before labels')


def label_barrier(p,parent,root):
    index=read(Path(root)/'capture_index_v1.json');generation=read(Path(root)/'worker_result_v1.json')
    index_check(p,index,generation,root,parent['nonce']);return index,generation
