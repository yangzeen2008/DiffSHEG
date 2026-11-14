"""Same zero-update40-field probe, evidence-bound 6GiB/3GiB/4GiB profile."""
import copy
from pathlib import Path
from utils import c010_resource_GPU_probe_v1 as BASE
from utils import c010_isolated_quality_resource_contract_v3 as PROFILE
from utils.c010_es_owned_process import file_binding,require

ROOT=BASE.ROOT;D=BASE.D;W=BASE.W;FS=BASE.FS
read=BASE.read;digest=BASE.digest;sources=BASE.sources;fixtures=BASE.fixtures
DEFAULT=ROOT/'logs/c010_resource_GPU_probe_runtime_v2_20261026/disabled_protocol_v2.json'
RESTORE=ROOT/'logs/c010_W32_restore_probe_real_20261025T162356Z/final_handoff_v1.json'
LIMITS=dict(BASE.LIMITS,minimum_free_GPU_bytes=6<<30,GPU_allocated_bytes=3<<30,GPU_reserved_bytes=4<<30)


def build(path):
    base=BASE.load();h=read(RESTORE);prior=PROFILE.load()
    require(h['status']=='ACTUAL_W32_GPU_RESTORE_AND_INITIAL_REPLAY_CPU_VERIFIED_RESOURCES_CLOSED' and h['actual_fields']==32
        and h['actual_VJPs']==h['actual_updates']==h['optimizer_steps']==0 and h['resources_closed']
        and h['peak_GPU_allocated_bytes']<3<<30 and h['peak_GPU_reserved_bytes']<4<<30,'Actual same-model zero-update memory evidence')
    for b in h['bindings']:require(file_binding(b['path'])==b,'Restoration evidence unchanged')
    keys=('minimum_free_GPU_bytes','GPU_allocated_bytes','GPU_reserved_bytes')
    require(all(prior['limits'][k]==LIMITS[k] for k in keys),'Existing serial no-update resource profile, not a new untested allocator ceiling')
    p=copy.deepcopy(base);p.update(schema='c010_resource_GPU_probe_protocol_v2',protocol_file=str(Path(path).resolve()),limits=LIMITS,
        base_probe_protocol_binding=file_binding(BASE.DEFAULT),zero_update_memory_evidence_binding=file_binding(RESTORE),
        serial_resource_profile_binding=file_binding(PROFILE.DEFAULT),resource_profile_scope='THIS_ZERO_UPDATE_PROBE_ONLY_NOT_TRAINING',
        execution_entrypoint=str(ROOT/'assets/run_c010_resource_GPU_probe_v2.py'))
    extra=[file_binding(ROOT/x) for x in ('utils/c010_resource_GPU_probe_v2.py','assets/run_c010_resource_GPU_probe_v2.py')]
    extra += [p[k] for k in ('base_probe_protocol_binding','zero_update_memory_evidence_binding','serial_resource_profile_binding')]
    p['source_bindings']=list({b['path']:b for b in p['source_bindings']+extra}.values());return p


def load(path=DEFAULT):
    path=Path(path).resolve();p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in ('execution_enabled','execution_ready')),'Only independent zero-update memory-profile version')
    require(all(type(p[k]) is bool for k in ('execution_enabled','execution_ready')),'Typed diagnostic flags');sources(p);return p


def admit(p,b):
    require(p['execution_enabled'] is p['execution_ready'] is True,'Version2 zero-update probe disabled before model/child')
    require(p==load(p['protocol_file']) and type(b) is dict and b['bytes']<=65536 and file_binding(b['path'])==b,'Exact saved v2 probe/scope')
    a=read(b['path']);require(a['schema']=='c010_resource_GPU_probe_start_v2' and a['source']=='direct_user_message' and bool(a['user_instruction'])
        and a['intent']=='one_zero_update_W32_guard_volume_GPU_comparison' and a['protocol_sha256']==digest(p) and a['fields_cap']==40
        and a['VJPs']==a['updates']==a['optimizer_instances']==0 and a['limits']==LIMITS and a['allow_retry'] is a['allow_extension'] is False,'One zero-update resource comparison; no training or retry')
