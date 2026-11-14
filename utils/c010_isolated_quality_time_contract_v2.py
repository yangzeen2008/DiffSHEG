"""A separate once-only100-minute wall budget; numerical quality rules unchanged."""
from pathlib import Path
from utils import c010_isolated_quality_contract_v1 as BASE
from utils.c010_es_owned_process import file_binding,require

ROOT=BASE.ROOT
DESIGN=ROOT/'logs/c010_isolated_quality_time_design_v2_20261025/disabled_time_design_v2.json'
DEFAULT=ROOT/'logs/c010_isolated_quality_time_v2_20261025/disabled_protocol_v2.json'
read=BASE.read;digest=BASE.digest;sources=BASE.sources
case_token=BASE.case_token;check_case_token=BASE.check_case_token;check_case_exit=BASE.check_case_exit;label_barrier=BASE.label_barrier


def load(path=DEFAULT):
    path=Path(path).resolve();p=read(path);base=BASE.load();d=read(DESIGN)
    require(p['schema']=='c010_isolated_quality_time_protocol_v2' and p['protocol_file']==str(path),'Explicit new time-budget version')
    require(p['base_isolated_protocol_binding']==file_binding(BASE.DEFAULT) and p['time_design_binding']==file_binding(DESIGN),'Original isolated implementation and measured time design')
    excluded={'schema','protocol_file','execution_enabled','execution_ready','limits','source_bindings'}
    require(all(p[k]==v for k,v in base.items() if k not in excluded),'No numerical, case, endpoint, scoring or process change')
    require(d['old_limits']==base['limits'] and d['new_shared_worker_seconds']==6000 and p['limits']==d['limits'],'Only measured new wall budget')
    changed={k for k in p['limits'] if p['limits'][k]!=base['limits'][k]}
    require(changed=={'worker_seconds','watchdog_seconds','owner_seconds'} and p['limits']['worker_seconds']==6000
        and p['limits']['watchdog_seconds']==6060 and p['limits']['owner_seconds']==6120,'Exact separate100-minute shared cutoff')
    require(all(type(p[k]) is bool for k in BASE.OLD.FLAGS) and p['automatic_retry'] is p['automatic_extension'] is p['default_promotion'] is False,'New typed one-attempt scope only')
    require(p['field_cap']==51200 and p['AD']==p['updates']==p['optimizer_instances']==0 and p['training_authorized'] is False,'No additional fields or training')
    for b in (d['failed_protocol_binding'],d['failed_lifecycle_binding'],d['throughput_stop_binding']):require(file_binding(b['path'])==b,'Original failure remains immutable')
    sources(p);return p


def admit(p,b):
    require(all(p[k] is True for k in BASE.OLD.FLAGS),'New100-minute runtime disabled before scope or execution')
    require(type(b) is dict and b['bytes']<=65536 and file_binding(b['path'])==b,'Separate new time-budget scope')
    a=read(b['path'])
    require(a['schema']=='c010_isolated_quality_time_start_v2' and a['source']=='direct_user_message' and bool(a['user_instruction'])
        and a['intent']=='one_fixed_U16_W16_isolated_quality_100min_zero_updates' and a['protocol_sha256']==digest(p)
        and a['fields']==51200 and a['AD']==a['updates']==0 and a['limits']==p['limits'] and a['allow_retry'] is a['allow_extension'] is False,'One new100-minute attempt, never extend or reuse58-minute scope')
