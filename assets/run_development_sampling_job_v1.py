"""E185 one complete sampling job preparation; actual CLI remains fail-closed.

Injected CPU fixtures exercise the frozen full scheduling and durable journal.
No fixture or boolean callback is a capability to dispatch a GPU process.
"""
from pathlib import Path
import json
import math
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

class JobError(RuntimeError):pass

def require(ok,message):
    if not ok:raise JobError(message)

def failure_fact(error):
    return dict(type=type(error).__name__,message=str(error),errno=getattr(error,'errno',None),winerror=getattr(error,'winerror',None))

class FailureLedger:
    """Keep the first observed error even if frozen finally raises another."""
    def __init__(self):self.first=None;self.primary=None;self.secondary=[]
    def observe(self,label,error):
        fact=dict(stage=label,**failure_fact(error))
        if self.first is None:self.first=error;self.primary=fact
        elif error is not self.first:self.secondary.append(fact)
    def invoke(self,label,action,*args,**kwargs):
        if label=='backend:close':
            # Frozen runtime's finally may mask an error raised by its own
            # validation (outside an observed component method).
            active=sys.exc_info()[1]
            if active is not None:self.observe('frozen_scheduler:primary_before_cleanup',active)
        try:return action(*args,**kwargs)
        except BaseException as error:self.observe(label,error);raise

class _Observed:
    def __init__(self,value,ledger,label):object.__setattr__(self,'_value',value);object.__setattr__(self,'_ledger',ledger);object.__setattr__(self,'_label',label)
    def __getattr__(self,key):
        value=getattr(self._value,key)
        if callable(value):
            def observed(*args,**kwargs):return self._ledger.invoke(self._label+':'+key,value,*args,**kwargs)
            return observed
        return value
    def __setattr__(self,key,value):setattr(self._value,key,value)

def run_fixture_job(mode,backend,monitor,journal,*,clock,reference=None,seed=None,repetition=None,measured_order=None):
    """Complete CPU fixture job only. Actual admission is not implemented here."""
    require(mode in ('reference','timing'),'Single prescribed job mode')
    require(getattr(backend,'fixture_only',None) is True and getattr(monitor,'fixture_only',None) is True
            and getattr(journal,'fixture_only',None) is True,'All injected components must declare CPU fixture scope')
    require(type(monitor.field_calls) is int and monitor.field_calls==0,'Fresh call ledger')
    from assets import development_sampling_runtime_v1 as runtime
    ledger=FailureLedger();b=_Observed(backend,ledger,'backend');m=_Observed(monitor,ledger,'monitor');j=_Observed(journal,ledger,'journal')
    # Backend prehook/check calls inside sample must use the observed monitor.
    previous=getattr(backend,'monitor',None)
    if previous is not None:backend.monitor=m
    result=None;raised=None
    try:
        if mode=='reference':result=runtime.run_reference(b,m,j,clock=clock)
        else:result=runtime.run_timing(reference,b,m,j,seed=seed,repetition=repetition,measured_order=measured_order,clock=clock)
    except BaseException as error:
        raised=error;ledger.observe('frozen_scheduler_terminal',error)
    finally:
        if previous is not None:backend.monitor=previous
    if raised is not None:
        fact=dict(schema='development_sampling_single_job_failure_v1',status='CPU_FIXTURE_REJECTED_PARTIAL_RETAINED',
            fixture_only=True,primary_failure=ledger.primary,secondary_failures=ledger.secondary,
            entered_synthetic_field_calls=monitor.field_calls,completed_windows=getattr(journal,'window_count',None),
            completed_chains=getattr(journal,'chain_count',None),failed_window_completion='UNKNOWN',
            model_calls=0,optimizer_updates=0,actual_gpu_launches=0,scientific_completion=False,
            parent_cleanup_verified=False,automatic_task_retries=0,budget_extension=False)
        # No writes after failure: a spent deadline must not be renewed for diagnostics.
        return fact
    require(result['fixture_only'] is True and result['optimizer_updates']==0 and result['scientific_completion'] is False,'Fixture result is not scientific admission')
    result['primary_failure']=None;result['secondary_failures']=[]
    result['actual_gpu_launches']=0;result['model_calls']=0
    return result

def validate_reference_terminal(value):
    """Refuse array-only, fixture or pre-cleanup records as actual authority."""
    require(type(value) is dict and value.get('fixture_only') is False,'Actual full reference required')
    require(value.get('status')=='PASS_INDEPENDENT_FULL_REFERENCE_FINAL_OUTCOME','Independent full reference terminal required')
    require(value.get('actual_field_calls')==6600 and type(value.get('actual_field_calls')) is int,'Exact real reference calls')
    require(value.get('completed_windows')==33 and type(value.get('completed_windows')) is int
            and value.get('completed_chains')==2 and type(value.get('completed_chains')) is int,'Complete reference support')
    require(value.get('state_unchanged') is True and value.get('model_hash_before')==value.get('model_hash_after')
            and value.get('model_hash_before')=='47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5','Complete encoder state identity')
    require(value.get('parent_cleanup_verified') is True and value.get('native_owned_members_after_cleanup')==0
            and type(value.get('native_owned_members_after_cleanup')) is int,'Native final cleanup required')
    require(value.get('optimizer_updates')==0 and type(value.get('optimizer_updates')) is int
            and value.get('independent') is True,'Independent zero-update full reference')
    # Structural validation intentionally cannot grant real admission.
    return dict(status='REFERENCE_STRUCTURE_VALIDATED_REQUIRES_FILE_AUTHORITY',actual_admission=False)

def describe():
    return dict(schema='development_sampling_single_job_entry_v1',status='CPU_PREPARED_ACTUAL_ENTRY_NOT_CONNECTED',
        execution_ready=False,actual_gpu_launches=0,model_calls=0,optimizer_updates=0,training_authorized=False,
        reference_counts=dict(field_calls=6600,windows=33,chains=2),timing_counts=dict(field_calls=8500,windows=51,chains=3),
        native_full_supervisor_implemented=False,fresh_proof_gate_connected=False,reference_file_authority_connected=False,
        automatic_task_retries=0,budget_extension=False,sealed_holdout_read=False,postprocessing=False)

def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    if argv==['--describe'] or not argv:
        print(json.dumps(describe(),sort_keys=True));return 0
    # Even a path alias or --execute --describe cannot trigger filesystem reads.
    print(json.dumps(dict(status='NOT_ADMITTED',reason='FRESH_FULL_NATIVE_GATE_AND_SUPERVISOR_PENDING',
        execution_ready=False,model_calls=0,actual_gpu_launches=0,optimizer_updates=0,training_authorized=False),sort_keys=True));return 2

if __name__=='__main__':raise SystemExit(main())
