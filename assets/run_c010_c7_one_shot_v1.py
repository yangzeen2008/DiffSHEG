"""Named future C7 outer supervisor; no authorization is issued by this file.

Requires new explicit-start files, then atomically consumes exactly one claim.
No process or run is created by imports or source/disabled-contract review.
"""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_c7_one_shot_runtime_v1 as R
from assets import c010_c7_one_shot_admission_v1 as A

RUN_ID,PREP,OUT,CLAIM=A.RUN_ID,A.ACTIVATION,A.OUTPUT,A.CLAIM
SOURCE=ROOT/'assets/run_c010_auxiliary_pair_20261106_single_v4.py'
SOURCE_SHA='3fd4e55e7673d49e30f38a994d81ea78527be154f56ea0cef97957bc6a03f176'


def load_plan():
    return A.load_activation(starting=not CLAIM.exists())


def declared_functions():
    raw=SOURCE.read_bytes()
    R.require(hashlib.sha256(raw).hexdigest()==SOURCE_SHA,'Bound previous outer supervisor source')
    tree=ast.parse(raw.decode('utf-8'));functions=[];audit=[]
    for name in ('save','owner','latest_event','supervise'):
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        changed=ast.parse(ast.unparse(node)).body[0]
        replacements=[]
        for value in ast.walk(changed):
            if isinstance(value,ast.Constant) and type(value.value) is int and value.value==7200:
                replacements.append(dict(before=7200,after=6000));value.value=6000
            elif isinstance(value,ast.Constant) and value.value=='FIXED_PAIR_DIAGNOSTIC_COMPLETE':
                replacements.append(dict(before=value.value,after='C7_SINGLE_ATTEMPT_COMPLETE_NOT_QUALITY_ADMISSION'))
                value.value='C7_SINGLE_ATTEMPT_COMPLETE_NOT_QUALITY_ADMISSION'
        masked=copy.deepcopy(changed)
        for value in ast.walk(masked):
            if isinstance(value,ast.Constant) and type(value.value) is int and value.value==6000:value.value=7200
            elif isinstance(value,ast.Constant) and value.value=='C7_SINGLE_ATTEMPT_COMPLETE_NOT_QUALITY_ADMISSION':
                value.value='FIXED_PAIR_DIAGNOSTIC_COMPLETE'
        R.require(ast.dump(masked)==ast.dump(node),'Outer supervisor changes only named literals')
        # Literal-only changes; leave transport, O_EXCL claim, STOP and cleanup intact.
        functions.append(changed);audit.append(dict(node=name,literal_changes=replacements))
    ns=dict(globals())
    import psutil
    ns['psutil']=psutil
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions,type_ignores=[])),
                 'C7_one_shot_outer_supervisor_6000_seconds','exec'),ns)
    return ns,audit


def owner():
    plan,_=A.load_activation();A.require_claim(plan)
    ns,_=declared_functions();return ns['owner']()


def supervise():
    # Fail closed before compiling process declarations if no current user authorization exists.
    A.load_activation(starting=True)
    ns,_=declared_functions();return ns['supervise']()


if __name__=='__main__':
    if sys.argv[1:]==['--owner']:owner()
    else:
        R.require(sys.argv[1:]==['--start-single'],'Only the new named one-shot entry')
        supervise()
