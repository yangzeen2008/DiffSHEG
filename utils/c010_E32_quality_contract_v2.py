"""Separate disabled quality v2 selecting an all16 pre-label raw preflight."""
from pathlib import Path
from utils import c010_E32_quality_contract_v1 as BASE
from utils.c010_es_owned_process import file_binding,require

ROOT=BASE.ROOT;T=BASE.T;FLAGS=BASE.FLAGS;LIMITS=BASE.LIMITS
read=BASE.read;digest=BASE.digest;schedule=BASE.schedule;endpoint_metadata=BASE.endpoint_metadata
bind_endpoint=BASE.bind_endpoint;case_check=BASE.case_check;generation_metadata=BASE.generation_metadata
label_barrier=BASE.label_barrier;journal_accounting=BASE.journal_accounting
DEFAULT=ROOT/'logs/c010_E32_quality_preflight_v2_CPU_20261026/disabled_template_v2.json'
FILES=('utils/c010_E32_quality_contract_v2.py','utils/c010_E32_quality_preflight_v2.py','assets/run_c010_E32_quality_v2.py')


def build(path=DEFAULT,endpoint=None):
    p=BASE.build(path,endpoint)
    p.update(schema='c010_E32_fixed16_quality_protocol_v2',raw_preflight_version=2,
        status='E32_QUALITY_V2_UNBOUND_TEMPLATE' if endpoint is None else 'BOUND_E32_QUALITY_V2_DISABLED',base_template_binding=file_binding(BASE.DEFAULT))
    p['local_bindings'] += [file_binding(ROOT/f) for f in FILES]+[file_binding(BASE.DEFAULT)]
    return p


def load(path=DEFAULT):
    path=Path(path).resolve();p=read(path);endpoint=None if p['endpoint'] is None else bind_endpoint(p['endpoint']['learning_root'])
    expected=build(path,endpoint)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Only explicit v2 quality flags may differ')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed quality v2 flags')
    return p


def sources(p):
    require(p==load(p['protocol_file']),'Exact quality v2 plan')
    for b in p['local_bindings']+p['source_bindings']+list(p['stats'].values()):require(file_binding(b['path'])==b,'Quality v2 source changed')
    if p['endpoint'] is not None:require(file_binding(p['endpoint']['snapshot']['binding']['path'])==p['endpoint']['snapshot']['binding'],'Exact bound E32 weight bytes')


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'E32 quality v2 disabled before scope,output,model or labels')
    require(p['endpoint'] is not None and p==load(p['protocol_file']),'Actual completed E32 endpoint required')
    require(type(scope) is dict and scope['bytes']<=65536 and file_binding(scope['path'])==scope,'Separate v2 zero-update quality start')
    a=read(scope['path'])
    require(a['schema']=='c010_E32_fixed16_quality_v2_start_v1' and a['source']=='direct_user_message' and a['intent']=='one_E32_fixed16_quality'
        and bool(a['user_instruction']) and a['protocol_sha256']==digest(p) and a['field_cap']==25600 and a['AD']==a['updates']==0
        and a['limits']==LIMITS and a['allow_retry'] is a['allow_extension'] is False,'Dedicated v2 quality-only scope,not old learning/quality scope')
