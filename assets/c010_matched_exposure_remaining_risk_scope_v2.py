"""Supply only the missing copy global to the unchanged fixed-risk run."""
import builtins
import copy
import dis
import types

from assets import c010_matched_exposure_evaluation_math_v1 as N
from assets import c010_matched_exposure_remaining_scope_v1 as S
from assets.c010_matched_exposure_training_v1 import clone,require

manifest=S.manifest
EvaluationServices=S.EvaluationServices

def unresolved_globals(function):
    def names(code):
        result={i.argval for i in dis.get_instructions(code) if i.opname=='LOAD_GLOBAL'}
        for c in code.co_consts:
            if isinstance(c,types.CodeType):result.update(names(c))
        return result
    return names(function.__code__)-set(function.__globals__)-set(vars(builtins))

def risk_type():
    Adapter=N.risk_type();original=Adapter.run
    require(unresolved_globals(original)=={'copy'},'Only the directly observed missing global; no unreviewed numeric repair')
    fixed=clone(original,copy=copy)
    require(fixed.__code__ is original.__code__ and not unresolved_globals(fixed),
        'Identical complete risk bytecode; all LOAD_GLOBAL names bound')
    require(set(fixed.__globals__)-set(original.__globals__)=={'copy'}
        and all(fixed.__globals__[k] is v for k,v in original.__globals__.items()),'Only copy module supplied')
    Adapter.run=fixed
    return Adapter

def evaluation_port():
    return clone(S.evaluation_port(),risk_type=risk_type)

run_remaining=clone(S.run_remaining,evaluation_port=evaluation_port)
