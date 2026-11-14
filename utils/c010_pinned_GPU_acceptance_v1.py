"""Minimal16-field acceptance of the final scanner under large owner+worker IO."""
import copy
from pathlib import Path
from utils import c010_resource_GPU_probe_v2 as BASE
from utils import c010_W32_pinned_resource_adapter_v6 as ADAPTER
from utils.c010_es_owned_process import file_binding,require

ROOT=BASE.ROOT;D=BASE.D;W=BASE.W;read=BASE.read;digest=BASE.digest;sources=BASE.sources
DEFAULT=ROOT/'logs/c010_pinned_GPU_acceptance_runtime_20261026/disabled_protocol_v1.json'
LIMITS=dict(BASE.LIMITS,owner_seconds=240,worker_seconds=180,watchdog_seconds=210)


def build(path):
    p=copy.deepcopy(BASE.load());a=ADAPTER.load()
    p.update(schema='c010_pinned_GPU_acceptance_protocol_v1',protocol_file=str(Path(path).resolve()),limits=LIMITS,fields_cap=16,
        phases=[dict(name=name,policy='pinned',files=4654,warmup=warmup) for name,warmup in (('warmup',True),('pinned_4654',False))],
        execution_entrypoint=str(ROOT/'assets/run_c010_pinned_GPU_acceptance_v1.py'),
        pinned_adapter_binding=file_binding(ADAPTER.DEFAULT),census_CPU_binding=a['pinned_census_CPU_binding'],
        prior_GPU_comparison_binding=file_binding(ROOT/'logs/c010_resource_GPU_probe_v2_real_20261025T170723Z/final_handoff_v2.json'),
        owned_fixture_subdirectory='resource_fixture',owner_scans_large_output_tree=True)
    extra=[file_binding(ROOT/x) for x in ('utils/c010_pinned_GPU_acceptance_v1.py','assets/run_c010_pinned_GPU_acceptance_v1.py','utils/c010_pinned_output_scan_v2.py','assets/measure_c010_resource_cadence_v1.py')]
    extra += [p[k] for k in ('pinned_adapter_binding','census_CPU_binding','prior_GPU_comparison_binding')]
    p['source_bindings']=list({b['path']:b for b in p['source_bindings']+extra}.values());return p


def load(path=DEFAULT):
    path=Path(path).resolve();p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in ('execution_enabled','execution_ready')),'Exact minimal16-field acceptance, no old40-field sweep')
    require(all(type(p[k]) is bool for k in ('execution_enabled','execution_ready')),'Typed acceptance flags');sources(p);return p


def admit(p,b):
    require(p['execution_enabled'] is p['execution_ready'] is True,'Minimal acceptance disabled before any model/child')
    require(p==load(p['protocol_file']) and type(b) is dict and b['bytes']<=65536 and file_binding(b['path'])==b,'Exact saved acceptance scope')
    a=read(b['path']);require(a['schema']=='c010_pinned_GPU_acceptance_start_v1' and a['source']=='direct_user_message' and bool(a['user_instruction'])
        and a['intent']=='one_minimal16field_zero_update_pinned_scanner_GPU_acceptance' and a['protocol_sha256']==digest(p)
        and a['fields_cap']==16 and a['VJPs']==a['updates']==a['optimizer_instances']==0 and a['limits']==LIMITS
        and a['allow_retry'] is a['allow_extension'] is False,'This zero-update acceptance only, never a training retry')


def volume_check(p,root):
    from utils.c010_pinned_output_scan_v2 import live_output_sizes
    root=Path(root).resolve();folder=root/p['owned_fixture_subdirectory'];m=read(root/'volume_fixture_v1.json')
    expected=next(x for x in p['fixtures'] if x['files']==4654)
    require(Path(m['path']).resolve()==folder and m['files']==4654 and m['model_payload'] is False,'Exact owned synthetic volume')
    require(sum(1 for x in folder.rglob('*') if x.is_file())==4654 and live_output_sizes(folder)[0]==m['total_bytes']==expected['total_bytes'],'Unchanged complete metadata volume')
