"""Sparse-journal owned version, same fixed512 science, disabled default."""
import copy
from pathlib import Path
from utils import c010_W32_owned_contract_v2 as BASE
from utils.c010_es_owned_process import file_binding,require

ROOT=BASE.ROOT;W=BASE.W;CORE=BASE.CORE;FLAGS=BASE.FLAGS
DEFAULT=ROOT/'logs/c010_W32_owned_runtime_v3_20261025/disabled_protocol_v3.json'
read=BASE.read;digest=BASE.digest;sources=BASE.sources;publication=BASE.publication


def build(path):
    p=copy.deepcopy(BASE.load());p.update(protocol_file=str(Path(path).resolve()),runtime_schema='c010_W32_owned_runtime_v3',base_owned_protocol_binding=file_binding(BASE.DEFAULT),
        progress_journal_version=3,public_training_entrypoint=str(ROOT/'assets/run_c010_W32_owned_training_v3.py'))
    paths=('utils/c010_W32_owned_contract_v3.py','utils/c010_W32_progress_journal_v3.py','assets/run_c010_W32_owned_training_v3.py')
    extra=[file_binding(ROOT/x) for x in paths]+[file_binding(BASE.DEFAULT),file_binding(ROOT/'logs/c010_W32_owned_runtime_CPU_v2_20261025/CPU_check_v2.json')]
    p['source_bindings']=list({b['path']:b for b in p['source_bindings']+extra}.values());return p


def load(path=DEFAULT):
    p=CORE.load(path);base=BASE.load()
    require(p['runtime_schema']=='c010_W32_owned_runtime_v3' and p['base_owned_protocol_binding']==file_binding(BASE.DEFAULT) and p['progress_journal_version']==3,'Separate sparse-journal runtime version')
    excluded={'protocol_file','runtime_schema','public_training_entrypoint','source_bindings'}|set(FLAGS)
    require(all(p[k]==v for k,v in base.items() if k not in excluded) and p['public_training_entrypoint']==str(ROOT/'assets/run_c010_W32_owned_training_v3.py'),'No science, limits or numerical reader changes')
    sources(p);return p


def admit(p,scope):
    require(all(p[k] is True for k in FLAGS),'Journaled continuation disabled before process/data/optimizer')
    require(p==load(p['protocol_file']),'Exact saved journal version');CORE.admit(p,scope)
