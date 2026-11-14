"""Owned-runtime metadata on the frozen continuation core; no model imports."""
import copy
from pathlib import Path
from utils import c010_W32_extension_contract_v1 as CORE
from utils.c010_es_owned_process import file_binding,require

ROOT=CORE.ROOT;W=CORE.W;FLAGS=CORE.FLAGS
DEFAULT=ROOT/'logs/c010_W32_owned_runtime_v2_20261025/disabled_protocol_v2.json'
read=CORE.read;digest=CORE.digest;sources=CORE.sources


def build(path):
    base=CORE.load();p=copy.deepcopy(base)
    p.update(protocol_file=str(Path(path).resolve()),runtime_schema='c010_W32_owned_runtime_v2',base_core_protocol_binding=file_binding(CORE.DEFAULT),
        training_process_owner_implemented=True,real_training_ports_implemented=True,full_quality_runner_implemented=False,
        public_training_entrypoint=str(ROOT/'assets/run_c010_W32_owned_training_v2.py'))
    files=('utils/c010_W32_owned_contract_v2.py','utils/c010_W32_continuation_ports_v2.py','utils/c010_W32_continuation_readback_v2.py','assets/run_c010_W32_owned_training_v2.py')
    extra=[file_binding(ROOT/x) for x in files]+[file_binding(CORE.DEFAULT),file_binding(CORE.DEFAULT.parent/'core_implementation_handoff_v1.json')]
    p['source_bindings']=list({b['path']:b for b in base['source_bindings']+extra}.values());return p


def load(path=DEFAULT):
    p=CORE.load(path);base=CORE.load()
    require(p['runtime_schema']=='c010_W32_owned_runtime_v2' and p['base_core_protocol_binding']==file_binding(CORE.DEFAULT),'Separate owned runtime version')
    excluded={'protocol_file','source_bindings','public_training_entrypoint','training_process_owner_implemented','real_training_ports_implemented'}|set(FLAGS)
    require(all(p[k]==v for k,v in base.items() if k not in excluded),'No continuation science or budget change')
    require(p['training_process_owner_implemented'] is p['real_training_ports_implemented'] is True and p['full_quality_runner_implemented'] is False
        and p['public_training_entrypoint']==str(ROOT/'assets/run_c010_W32_owned_training_v2.py'),'Training runtime only, quality remains separate')
    for b in read(CORE.DEFAULT.parent/'core_implementation_handoff_v1.json')['bindings']:require(file_binding(b['path'])==b,'Frozen accepted core proof')
    sources(p);return p


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'Owned continuation disabled before process/data/optimizer')
    require(p==load(p['protocol_file']),'Exact owned version')
    CORE.admit(p,scope)


def publication(p,w,reader):
    view=CORE.classify(p,w)
    require(w['origin']=='prospective_learning' and reader['origin']=='prospective_learning' and reader['status']=='W32_CONTINUATION_FULL_CPU_READBACK_PASS_NOT_QUALITY'
        and reader['snapshots']==513 and reader['independent_Adam_steps']==512 and reader['observation_sets']==64
        and reader['worker_binding']['sha256'] and reader['operation_passed']==view['operation_passed'],'Actual full worker and readback, no fixture admission')
    passed=view['operation_passed']
    return ('completion_v2.json' if passed else 'operation_stop_v2.json'),dict(schema='c010_W32_owned_training_terminal_v2',
        status='W32_PLUS512_OPERATION_COMPLETE_NOT_QUALITY' if passed else 'W32_PLUS512_OPERATION_STOP_NOT_QUALITY',operation_passed=passed,
        initial_absolute_step=32,absolute_step=544,updates_since_resume=512,fields=4224,quality_evaluated=False,quality_eligible=False,automatic_quality_start=False,default_promotion=False,queued_actions=[])
