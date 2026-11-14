"""Separate serial-inference resource policy; original time/cases/quality fixed."""
from pathlib import Path
from utils import c010_isolated_quality_time_contract_v2 as BASE
from utils.c010_es_owned_process import file_binding,require

ROOT=BASE.ROOT
DESIGN=ROOT/'logs/c010_isolated_quality_resource_design_v3_20261025/disabled_resource_design_v3.json'
DEFAULT=ROOT/'logs/c010_isolated_quality_resource_v3_20261025/disabled_protocol_v3.json'
read=BASE.read;digest=BASE.digest;sources=BASE.sources
case_token=BASE.case_token;check_case_token=BASE.check_case_token;check_case_exit=BASE.check_case_exit;label_barrier=BASE.label_barrier


def load(path=DEFAULT):
    path=Path(path).resolve();p=read(path);base=BASE.load();d=read(DESIGN)
    require(p['schema']=='c010_isolated_quality_resource_protocol_v3' and p['protocol_file']==str(path),'Separate serial resource version')
    require(p['base_time_protocol_binding']==file_binding(BASE.DEFAULT) and p['resource_design_binding']==file_binding(DESIGN),'Exact authorized100-minute source and measured memory design')
    excluded={'schema','protocol_file','execution_enabled','execution_ready','limits','source_bindings'}
    require(all(p[k]==v for k,v in base.items() if k not in excluded),'No case, endpoint, numerical, scoring, process or time change')
    require(d['old_limits']==base['limits'] and p['limits']==d['limits'],'Exact measured resource adjustment')
    changed={k for k in p['limits'] if p['limits'][k]!=base['limits'][k]}
    require(changed=={'minimum_free_GPU_bytes','GPU_allocated_bytes','GPU_reserved_bytes'} and p['limits']['minimum_free_GPU_bytes']==6<<30
        and p['limits']['GPU_allocated_bytes']==3<<30 and p['limits']['GPU_reserved_bytes']==4<<30,'Startup6GiB with tighter3/4GiB allocator caps')
    for row in d['evidence']:
        require(file_binding(row['binding']['path'])==row['binding'],'Actual prior memory evidence unchanged')
        w=read(row['binding']['path']);require(w['fields']==1600 and w['failure'] is None and w['peak_GPU_allocated_bytes']==row['allocated']<3<<30
            and w['peak_GPU_reserved_bytes']==row['reserved']<4<<30,'Three actual cases fit tighter caps')
    require(len(d['evidence'])==3 and p['limits']['worker_seconds']==6000 and p['field_cap']==51200 and p['case_worker_seconds']==330,'Original bounded100-minute single attempt')
    require(all(type(p[k]) is bool for k in ('execution_enabled','execution_ready')) and p['training_authorized'] is False
        and p['automatic_retry'] is p['automatic_extension'] is p['default_promotion'] is False,'No training, retries, extensions or promotion')
    sources(p);return p


def admit(p,b):
    require(p['execution_enabled'] is p['execution_ready'] is True,'Serial resource version disabled')
    require(type(b) is dict and b['bytes']<=65536 and file_binding(b['path'])==b,'New exclusive resource-version scope')
    a=read(b['path'])
    require(a['schema']=='c010_isolated_quality_resource_start_v3' and a['source']=='direct_user_message' and bool(a['user_instruction'])
        and a['intent']=='one_fixed_U16_W16_quality_100min_serial_resource_zero_updates' and a['protocol_sha256']==digest(p)
        and a['fields']==51200 and a['AD']==a['updates']==0 and a['limits']==p['limits'] and a['allow_retry'] is a['allow_extension'] is False,'Exact one authorized zero-update evaluation, separate resource budget')
