"""One bounded zero-update GPU guard-volume comparison, separate admission."""
import copy
from pathlib import Path
from utils import c010_W32_restore_probe_v1 as D
from utils.c010_es_owned_process import file_binding,require

ROOT=D.ROOT;W=D.W;read=D.read;digest=D.digest;sources=D.sources
DEFAULT=ROOT/'logs/c010_resource_GPU_probe_runtime_20261026/disabled_protocol_v1.json'
FS=ROOT/'logs/c010_resource_cadence_real_FS_20261026/measurement_v1.json'
LIMITS=dict(D.LIMITS,owner_seconds=360,worker_seconds=300,watchdog_seconds=330,CPU_scoring_seconds=60)


def build(path):
    base=D.load();f=read(FS)
    p={k:copy.deepcopy(base[k]) for k in ('source_endpoint','source_lineage','original_candidate_binding','parent','parent_loader_source_bindings','factory_handoff_binding','source_rate','old_observations_binding')}
    p.update(schema='c010_resource_GPU_probe_protocol_v1',protocol_file=str(Path(path).resolve()),execution_enabled=False,execution_ready=False,
        training_authorized=False,parameter_updates_permitted=False,limits=LIMITS,fields_cap=40,VJPs=0,updates=0,optimizer_instances=0,
        filesystem_measurement_binding=file_binding(FS),fixtures=f['fixtures'],baseline=base['baseline_monitors'][0],monitor_task=base['tasks'][0],phase_seconds=30.,
        phases=[dict(name=name,policy=policy,files=n,warmup=warmup) for name,policy,n,warmup in (
            ('warmup','paced',772,True),('legacy_772','legacy',772,False),('paced_4654','paced',4654,False),('legacy_4654','legacy',4654,False),('paced_772','paced',772,False))],
        training_label_payloads=4,development_label_payload_reads=0,sealed_label_payload_reads=0,automatic_retry=False,automatic_extension=False,quality_evaluated=False,queued_actions=[])
    paths=('utils/c010_resource_GPU_probe_v1.py','assets/run_c010_resource_GPU_probe_v1.py','utils/c010_completed_sample_guard_v1.py')
    b=base['source_bindings']+[file_binding(ROOT/x) for x in paths]+[file_binding(FS)]+[file_binding(Path(x['path'])/'SYNTHETIC_RESOURCE_VOLUME_ONLY.json') for x in f['fixtures']]
    p['source_bindings']=list({x['path']:x for x in b}.values());return p


def fixtures(p):
    from utils.c010_ce_live_outputs import live_output_sizes
    for row in p['fixtures']:
        root=Path(row['path']).resolve();require(root.parent==FS.parent.resolve() and row['files'] in (772,4654) and row['model_payload'] is False,'Only declared synthetic volume')
        require(sum(1 for x in root.rglob('*') if x.is_file())==row['files'] and live_output_sizes(root)[0]==row['total_bytes'],'Volume unchanged, no payload execution')


def load(path=DEFAULT):
    path=Path(path).resolve();p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in ('execution_enabled','execution_ready')),'Exact40-field no-update GPU comparison')
    require(all(type(p[k]) is bool for k in ('execution_enabled','execution_ready')),'Typed diagnostic flags');sources(p);return p


def admit(p,b):
    require(p['execution_enabled'] is p['execution_ready'] is True,'GPU volume probe disabled before model or owned process')
    require(p==load(p['protocol_file']) and type(b) is dict and b['bytes']<=65536 and file_binding(b['path'])==b,'Exact protocol/scope')
    a=read(b['path']);require(a['schema']=='c010_resource_GPU_probe_start_v1' and a['source']=='direct_user_message' and bool(a['user_instruction'])
        and a['intent']=='one_zero_update_W32_guard_volume_GPU_comparison' and a['protocol_sha256']==digest(p) and a['fields_cap']==40
        and a['VJPs']==a['updates']==a['optimizer_instances']==0 and a['limits']==LIMITS and a['allow_retry'] is a['allow_extension'] is False,'Only this no-update comparison, never training retry')
