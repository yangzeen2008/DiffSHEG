"""Explicit resource adapter on the unchanged v3 scientific/journal contract."""
import copy
from pathlib import Path
from utils import c010_W32_owned_contract_v3 as BASE
from utils.c010_es_owned_process import file_binding,require

ROOT=BASE.ROOT;W=BASE.W;FLAGS=BASE.FLAGS;CORE=BASE.CORE
DEFAULT=ROOT/'logs/c010_W32_resource_adapter_v4_20261026/disabled_protocol_v4.json'
read=BASE.read;digest=BASE.digest;sources=BASE.sources;publication=BASE.publication
EXTRA=('execution_adapter_schema','execution_adapter_entrypoint','full_resource_sample_gap_seconds','base_journal_protocol_binding')


def build(path):
    p=copy.deepcopy(BASE.load());p.update(protocol_file=str(Path(path).resolve()),execution_adapter_schema='c010_W32_resource_adapter_v4',
        execution_adapter_entrypoint=str(ROOT/'assets/run_c010_W32_resource_adapter_v4.py'),full_resource_sample_gap_seconds=.25,base_journal_protocol_binding=file_binding(BASE.DEFAULT))
    new=[file_binding(ROOT/x) for x in ('utils/c010_W32_resource_adapter_v4.py','utils/c010_completed_sample_guard_v1.py','assets/run_c010_W32_resource_adapter_v4.py')]
    p['source_bindings']=list({b['path']:b for b in p['source_bindings']+new+[file_binding(BASE.DEFAULT)]}.values());return p


def load(path=DEFAULT):
    # The v3 schema and base public_training_entrypoint stay unchanged for the
    # existing W544 provenance reader. This separately named adapter is explicit.
    p=BASE.load(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Only the explicit resource adapter changes; fixed science/budgets intact')
    sources(p);return p


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'Resource adapter disabled before any launch')
    require(p==load(p['protocol_file']),'Exact saved resource adapter');BASE.admit(p,scope)
