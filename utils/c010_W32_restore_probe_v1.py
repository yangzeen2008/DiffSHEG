"""Bounded read-only W32 state/monitor replay, separate from training admission."""
import copy
from pathlib import Path
from utils import c010_W32_owned_contract_v3 as T
from utils.c010_es_owned_process import file_binding,require

ROOT=T.ROOT;read=T.read;digest=T.digest;sources=T.sources;W=T.W
DEFAULT=ROOT/'logs/c010_W32_restore_probe_runtime_20261026/disabled_protocol_v1.json'
LIMITS=dict(owner_seconds=660,worker_seconds=600,watchdog_seconds=630,CPU_scoring_seconds=60,
    worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
    minimum_available_host_bytes=12<<30,minimum_free_GPU_bytes=9<<30,minimum_free_output_disk_bytes=1<<30,output_bytes=64<<20,log_bytes=8<<20)


def build(path):
    t=T.load();oldroot=Path(t['source_protocol_binding']['path']).parent/'actual_run';old=read(oldroot/'worker_result_v1.json')
    p=dict(schema='c010_W32_restore_probe_protocol_v1',protocol_file=str(Path(path).resolve()),execution_enabled=False,execution_ready=False,
        training_authorized=False,parameter_updates_permitted=False,limits=LIMITS,fields=32,VJPs=0,updates=0,optimizer_instances=1,optimizer_steps_permitted=0,
        training_template_binding=file_binding(T.DEFAULT),source_endpoint=t['source_endpoint'],source_lineage=t['source_lineage'],
        original_candidate_binding=t['original_candidate_binding'],parent=t['parent'],parent_loader_source_bindings=t['parent_loader_source_bindings'],factory_handoff_binding=t['factory_handoff_binding'],
        source_rate=t['design']['learning_rate'],tasks=copy.deepcopy(t['tasks'][:4]),baseline_monitors=t['restored_baseline_monitors'],old_observations_binding=old['observations_binding'],
        training_label_payloads=4,selected_training_windows=16,development_label_payload_reads=0,sealed_label_payload_reads=0,
        quality_evaluated=False,automatic_retry=False,automatic_extension=False,default_promotion=False,queued_actions=[])
    paths=('utils/c010_W32_restore_probe_v1.py','utils/c010_W32_restore_probe_state_v1.py','assets/run_c010_W32_restore_probe_v1.py')
    b=t['source_bindings']+[file_binding(ROOT/x) for x in paths]+[file_binding(T.DEFAULT),p['source_endpoint']['binding'],p['old_observations_binding'],file_binding(oldroot/'worker_result_v1.json')]
    p['source_bindings']=list({x['path']:x for x in b}.values());return p


def load(path=DEFAULT):
    path=Path(path).resolve();p=read(path);expected=build(path)
    require(set(p)==set(expected) and all(p[k]==v for k,v in expected.items() if k not in ('execution_enabled','execution_ready')),'Exact independent32-field zero-update restore design')
    require(all(type(p[k]) is bool for k in ('execution_enabled','execution_ready')),'Typed diagnostic flags');sources(p);return p


def admit(p,b):
    require(p['execution_enabled'] is p['execution_ready'] is True,'Restore probe disabled before process/optimizer/model')
    require(p==load(p['protocol_file']),'Exact saved probe protocol')
    require(type(b) is dict and b['bytes']<=65536 and file_binding(b['path'])==b,'Single bound diagnostic scope')
    a=read(b['path']);require(a['schema']=='c010_W32_restore_probe_start_v1' and a['source']=='direct_user_message' and bool(a['user_instruction'])
        and a['intent']=='one_zero_update_W32_restore_and_initial32field_replay' and a['protocol_sha256']==digest(p)
        and a['fields']==32 and a['VJPs']==a['updates']==0 and a['optimizer_instances']==1 and a['limits']==LIMITS
        and a['allow_retry'] is a['allow_extension'] is False,'Restore-only scope never admits training or W544 quality')


def worker_gate(p,w):
    require(w['schema']=='c010_W32_restore_probe_worker_v1' and w['origin']=='actual_zero_update_restore_probe' and w['failure'] is None
        and w['fields']==32 and w['completed_tasks']==4 and w['VJPs']==w['updates']==w['optimizer_step_attempts']==0 and w['optimizer_instances']==1
        and w['all_states_unchanged'] is True and not any(w['forbidden_attempts'].values()),'Complete zero-update restore/replay worker')
    require(w['training_label_payload_reads']==4 and w['development_label_payload_reads']==w['sealed_label_payload_reads']==0,'Only existing training joins')
    require([m['task'] for m in w['monitors']]==p['tasks'] and [m['values'] for m in w['monitors']]==[m['values'] for m in p['baseline_monitors']],'Exact original4 W32 monitor values')
    require(w['restoration']['parameters_exact'] is w['restoration']['optimizer_state_exact'] is True and w['restoration']['absolute_step']==32
        and w['restoration']['source_binding']==p['source_endpoint']['binding'],'Own W32 parameters and full moments')
