"""Disabled full-census optimization on unchanged v3 continuation science."""
import copy
from pathlib import Path
from utils import c010_W32_resource_adapter_v4 as BASE
from utils.c010_es_owned_process import file_binding,require

ROOT=BASE.ROOT;W=BASE.W;FLAGS=BASE.FLAGS;CORE=BASE.CORE
DEFAULT=ROOT/'logs/c010_W32_pinned_resource_adapter_v5_20261026/disabled_protocol_v5.json'
CPU=ROOT/'logs/c010_pinned_scan_CPU_20261026/attempt02/CPU_verification_v1.json'
read=BASE.read;digest=BASE.digest;sources=BASE.sources;publication=BASE.publication


def build(path):
    proof=read(CPU)
    require(proof['status']=='NEW_FULL_CENSUS_EQUIVALENCE_AND_FS_COST_VERIFIED_NOT_GPU_VALIDATION' and proof['check_count']==26
        and proof['actual_parent_fields']==proof['updates']==0,'Accepted new census CPU evidence')
    for b in proof['bindings']:require(file_binding(b['path'])==b,'Accepted scanner/legacy/evidence source bytes unchanged')
    p=copy.deepcopy(BASE.load());p.update(protocol_file=str(Path(path).resolve()),execution_adapter_schema='c010_W32_pinned_resource_adapter_v5',
        execution_adapter_entrypoint=str(ROOT/'assets/run_c010_W32_pinned_resource_adapter_v5.py'),
        base_resource_adapter_binding=file_binding(BASE.DEFAULT),pinned_census_CPU_binding=file_binding(CPU))
    extra=[file_binding(ROOT/x) for x in ('utils/c010_W32_pinned_resource_adapter_v5.py','assets/run_c010_W32_pinned_resource_adapter_v5.py','utils/c010_pinned_output_scan_v1.py')]
    extra += [p['base_resource_adapter_binding'],p['pinned_census_CPU_binding']]
    p['source_bindings']=list({b['path']:b for b in p['source_bindings']+extra}.values());return p


def load(path=DEFAULT):
    path=Path(path).resolve();p=BASE.BASE.load(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in FLAGS),'Only the separately bound census adapter changes')
    sources(p);return p


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'Pinned census adapter disabled before resource probe/model/child')
    require(p==load(p['protocol_file']),'Exact saved pinned-census adapter');BASE.BASE.admit(p,scope)
