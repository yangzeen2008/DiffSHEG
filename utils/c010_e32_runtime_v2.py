"""Disabled E32 v2 adapter: only CPU first-moment readback is changed."""
from pathlib import Path
from utils import c010_e32_runtime_v1 as BASE
from utils.c010_es_owned_process import file_binding,require

ROOT=BASE.ROOT;FLAGS=BASE.FLAGS;LIMITS=BASE.LIMITS
read=BASE.read;digest=BASE.digest;tasks=BASE.tasks;Ledger=BASE.Ledger;drive=BASE.drive;journal_accounting=BASE.journal_accounting
DEFAULT=ROOT/'logs/c010_E32_readback_v2_runtime_CPU_20261026/disabled_protocol_v2.json'
FILES=('utils/c010_e32_readback_v2.py','utils/c010_e32_runtime_v2.py','assets/run_c010_E32_owned_v2.py')


def build(path=DEFAULT):
    p=BASE.build(path)
    p.update(schema='c010_E32_owned_learning_protocol_v2',status='ROUNDOFF_READBACK_V2_IMPLEMENTED_DISABLED_REAL_E32_NOT_EXECUTED',
        readback_version=2,base_disabled_protocol_binding=file_binding(BASE.DEFAULT),
        unchanged_ES_and_Adam_compute_ports='utils.c010_e32_real_ports_v1.RealPorts')
    p['local_bindings'] += [file_binding(ROOT/f) for f in FILES]+[file_binding(BASE.DEFAULT)]
    return p


def load(path=DEFAULT):
    path=Path(path).resolve();p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Only explicit E32 v2 flags may differ')
    require(all(type(p[k]) is bool for k in FLAGS),'Typed E32 v2 flags')
    return p


def sources(p):
    require(p==load(p['protocol_file']),'Exact E32 v2 protocol')
    for b in p['local_bindings']+p['inherited_source_bindings']+[p['E8_binding']]:require(file_binding(b['path'])==b,'E32 v2 source changed')


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'E32 v2 disabled before scope,output,model or payload access')
    require(p==load(p['protocol_file']),'Exact E32 v2 runtime')
    require(type(scope) is dict and scope['bytes']<=65536 and file_binding(scope['path'])==scope,'Separate bound E32 v2 single start')
    a=read(scope['path'])
    require(a['schema']=='c010_E32_v2_single_start_v1' and a['source']=='direct_user_message'
        and a['intent']=='one_E32_learning_only' and bool(a['user_instruction']) and a['protocol_sha256']==digest(p)
        and a['limits']==LIMITS and (a['fields'],a['VJPs'],a['updates'])==(166432,32,32)
        and a['allow_retry'] is a['allow_extension'] is False,'Exact new E32 v2 learning-only scope')
