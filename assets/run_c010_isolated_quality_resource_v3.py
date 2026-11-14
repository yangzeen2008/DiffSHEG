"""Single100-minute evaluation with measured serial-case memory caps."""
import argparse
import copy
from contextlib import contextmanager
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_isolated_quality_resource_contract_v3 as C
from assets import run_c010_isolated_quality_v1 as ORIGINAL
from utils.c010_es_owned_process import bounded_json,file_binding,watchdog,require


def build_protocol(path):
    base=C.BASE.load();d=C.read(C.DESIGN);p=copy.deepcopy(base)
    p.update(schema='c010_isolated_quality_resource_protocol_v3',protocol_file=str(Path(path).resolve()),execution_enabled=False,execution_ready=False,limits=d['limits'],
        base_time_protocol_binding=file_binding(C.BASE.DEFAULT),resource_design_binding=file_binding(C.DESIGN))
    extras=[file_binding(x) for x in (__file__,ROOT/'utils/c010_isolated_quality_resource_contract_v3.py',C.DESIGN,C.BASE.DEFAULT)]
    p['source_bindings']=list({b['path']:b for b in base['source_bindings']+extras}.values());return p


def prepare():
    C.DEFAULT.parent.mkdir(exist_ok=False);bounded_json(C.DEFAULT,build_protocol(C.DEFAULT));C.load()
    print(dict(status='SERIAL_RESOURCE_VERSION_PREPARED_DISABLED',new_fields=0,updates=0))


@contextmanager
def runtime_binding():
    old_contract,old_script=ORIGINAL.C,ORIGINAL.__file__
    try:ORIGINAL.C=C;ORIGINAL.__file__=__file__;yield
    finally:ORIGINAL.C=old_contract;ORIGINAL.__file__=old_script


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);g=parser.add_mutually_exclusive_group(required=True)
    for n in ('prepare','run','case-worker','scorer','watchdog'):g.add_argument('--'+n,action='store_true')
    for n in ('protocol','scope','out','token'):parser.add_argument('--'+n,type=Path)
    parser.add_argument('--token-sha');a=parser.parse_args()
    if a.prepare:prepare()
    else:
        p=C.load(C.DEFAULT if a.protocol is None else a.protocol);require(p['execution_enabled'] is p['execution_ready'] is True,'Resource template disabled')
        with runtime_binding():
            if a.run:ORIGINAL.run(p,a.out,file_binding(a.scope))
            elif a.case_worker or a.scorer:ORIGINAL.child_stage(p,a.token,a.token_sha,'case' if a.case_worker else 'scorer')
            else:bounded_json(Path(a.token).parent/'watchdog_receipt_v1.json',watchdog(a.token,a.token_sha))
