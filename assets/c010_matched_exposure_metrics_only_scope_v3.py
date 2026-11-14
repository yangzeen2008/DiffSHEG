"""CPU-only completion from current all30 and all11136 persisted risk rows.

No Torch, model, optimizer, sampler, risk forward or checkpoint read is needed.
Past failed neural host-state UNKNOWN is never filled by a scalar reconstruction.
"""
import builtins
import copy
import hashlib
import json
from pathlib import Path
import random
import shutil
import types

from assets import c010_matched_exposure_remaining_scope_v1 as S
from assets import c010_matched_exposure_evaluation_scope_v1 as E
from assets import c010_matched_exposure_evaluation_math_v1 as N
from assets import c010_auxiliary_bundle_fixed_risk_v1 as R
from assets.c010_matched_exposure_training_v1 import clone,require
from utils import c010_auxiliary_bundle_real_backend_v1 as B
from utils import c010_auxiliary_bundle_prepare_v1 as C

ROOT=Path(__file__).resolve().parents[1]
RISK_FAMILY=ROOT/'logs/c010_matched_exposure_remaining_evaluation_real_LAN_20261108_once_v2'

def manifest(protocol,pid):
    result=S.manifest(protocol,pid);origin=protocol['completed_risk_origin']
    require(origin['family']==str(RISK_FAMILY) and Path(origin['STOP']['path'])==RISK_FAMILY/'evaluation/fixed_risk/STOP.json'
        and origin['rows']==11136 and origin['new_risk_calls']==512 and len(origin['parts'])==44,'Only this current complete risk STOP')
    # Worker uses endpoint metadata, never weight files. Owner retains its own
    # separate final full-file integrity check; no grant is transferred from it.
    result['read_only_files']=[x for x in result['read_only_files'] if Path(x['path']).suffix.lower() not in ('.tar','.pt','.pth','.ckpt','.rng')]
    gated=set(result['generation_gated_files'])
    for binding in [origin['STOP']]+origin['parts']:
        path=Path(binding['path'])
        require(path.parent==RISK_FAMILY/'evaluation/fixed_risk' and path.suffix=='.json' and binding['bytes']<=1<<20,
            'Bounded current risk scalar-only input')
        result['read_only_files'].append(dict(binding,readers=['worker']));gated.add(binding['path'])
    result['generation_gated_files']=sorted(gated)
    return result

class EvaluationContext(S.EvaluationContext):
    authorize=clone(S.EvaluationContext.authorize,current_manifest=manifest)
    def __init__(self,grant,**kwargs):
        super().__init__(grant,**kwargs)
        seconds=self.protocol['completed_risk_origin']['remaining_phase_seconds']
        require(0<seconds<600,'No risk phase clock renewal even for scalar reconstruction')
        self.effective_phases=tuple((name,seconds if name=='FIXED_RISK_E9_A_B' else value) for name,value in self.effective_phases)

class EvaluationServices(S.EvaluationServices):
    _initialize_owned=clone(S.EvaluationServices._initialize_owned,EvaluationContext=EvaluationContext)

def reuse_risk(backend):
    backend._phase('FIXED_RISK_E9_A_B')
    origin=backend.context.protocol['completed_risk_origin'];stop=json.loads(B.read_bound(origin['STOP']).read_text('utf-8'))
    require(stop['risk_root_calls']==768 and stop['whole_root_calls']==24512 and stop['rows']==11136
        and stop['unpersisted_rows']==0 and stop['partial_flush_error'] is None and stop['partial_parts']==origin['parts'],
        'Actual512 plus carried256 and complete persisted rows; raw24512 preserved')
    require(all(x['before_sha256']==x['after_sha256'] and x['root_calls']==256 for x in stop['completed_model_states'])
        and stop['completed_model_states']==origin['model_states'],'All actual pre/post model witnesses unchanged')
    writer=R.RiskWriter(backend)
    for binding in origin['parts']:
        rows=json.loads(B.read_bound(binding).read_text('utf-8'))
        for row in rows:writer.append(row)
    require(len(writer.rows)==11136 and C.digest(writer.rows)==origin['row_canonical_sha256'],'No missing or changed risk value')
    definition=json.loads(B.read_bound(backend.spec['fixed_risk_definition']).read_text('utf-8'))
    # Reuse exactly the original full-nine summary function; only the writer
    # receiver differs. No loss, seed, model or row value is recomputed.
    Writer=N.risk_type().run.__globals__['RiskWriter']
    receipt=dict(status='REUSED_COMPLETE_RISK_ROWS_NOT_RUNTIME_ADMISSION',risk_root_calls=768,whole_root_calls=24768,
        raw_source_whole_root_calls=24512,explicit_carried_E9_risk_calls=256,current_worker_new_risk_calls=0,
        rows=11136,model_states=stop['completed_model_states'],phase_RNG_restored=None,
        source_neural_host_RNG_flags='UNKNOWN_NO_SUCCESS_TERMINAL_PRESERVED',source_STOP=origin['STOP'],
        optimizer_constructed=False,backward_or_VJP=0,optimizer_updates=0,sampling_calls=0,physical_quality_scores=0,automatic_retry=False)
    result=Writer.complete(writer,definition['grid'],receipt)
    result.update(status='REUSED_COMPLETE_RISK_ROWS',current_worker_new_risk_calls=0)
    backend.model_calls=24768  # explicitly cumulative carried provenance only
    return result

def score_method():
    from assets.c010_saved_endpoint_evaluation_backend_v1 import evaluation_score_method
    original=E.constant_clone(evaluation_score_method(),{'FIXED_RISK_NEW_ENDPOINTS_COMPLETE':'REUSED_COMPLETE_RISK_ROWS'})
    def invoke(backend,jobs):
        context=backend.context
        class Proxy:
            def __getattr__(self,name):return getattr(context,name)
            def spawn_role(self,role,*,job=None):
                if role=='physical_scorer' and job['track']=='E9':
                    require(job in backend.carried_E9['jobs'],'Only authenticated E9 metric producer skip');return None
                return context.spawn_role(role,job=job) if job is not None else context.spawn_role(role)
        backend.context=Proxy()
        try:return original(backend,jobs)
        finally:backend.context=context
    return invoke

def run_remaining(services,endpoints,family,material):
    import sys
    require('torch' not in sys.modules,'No Torch in this CPU-only role')
    import numpy as np
    ctx=services.context;ctx.authorize();spec=copy.deepcopy(ctx.protocol['backend_spec'])
    spec['owner_budget']=copy.deepcopy(ctx.protocol['evaluation_backend_budget'])
    backend=types.SimpleNamespace(out=ctx.root,spec=spec,context=ctx,saved_endpoints=ctx.protocol['saved_endpoints'],
        model_calls=0,generation_model_calls=0,training_model_calls=0,update_attempts=0,completed_updates=0,np=np,child=None)
    backend._counts=lambda:dict(model_calls=backend.model_calls,generation_model_calls=backend.generation_model_calls,
        training_model_calls=0,update_attempts=0,completed_updates=0)
    def check():
        import psutil
        ctx.check(backend._counts())
        require(psutil.Process().memory_info().rss<=spec['owner_budget']['host_rss_bytes']
            and shutil.disk_usage(backend.out).free>=16<<30,'Original CPU RSS and disk floor')
        require('torch' not in sys.modules,'No deferred Torch/model import')
    def phase(name,seconds=None):
        backend.stage_deadline=ctx.enter_phase(name);backend.phase=ctx.phase;check()
    backend._check=check;backend._phase=phase
    backend._save_json=services.evaluation_json
    backend._file_binding=lambda path:dict(path=str(Path(path).resolve()),bytes=Path(path).stat().st_size,sha256=B.file_hash(path))
    ctx.backend=backend
    host=random.getstate();np_host=np.random.get_state();errors=np.geterr()
    original_import=builtins.__import__
    def no_torch(name,*args,**kwargs):
        if name=='torch' or name.startswith('torch.'):raise ImportError('No Torch/model role')
        return original_import(name,*args,**kwargs)
    builtins.__import__=no_torch
    try:
        phase('SETUP');backend._save_json('endpoints.json',backend.saved_endpoints)
        receipts,captures=S.reuse_current_all30(backend,material)
        N.install_current_E9_score_inputs(backend)
        backend.fixed_risk_result=reuse_risk(backend)
        jobs=N.scoring_bundle_method()(backend,receipts,captures)
        for job in jobs:ctx.io.seal_file(job['bundle']['path'])
        decision=score_method()(backend,jobs)
        phase('FINAL_EVIDENCE_AUDIT')
        backend._save_json('metrics_result.json',decision)
        require(len(ctx.cpu_exit_receipts)==21 and all(x['exits']['all_recorded_owned_identities_exited'] for x in ctx.cpu_exit_receipts),
            'Actual20 physical producers plus original JSON child naturally exited')
    finally:
        builtins.__import__=original_import;random.setstate(host);np.random.set_state(np_host);np.seterr(**errors)
    after=np.random.get_state()
    require(random.getstate()==host and after[0]==np_host[0] and np.array_equal(after[1],np_host[1])
        and after[2:]==np_host[2:] and np.geterr()==errors,'Actual current CPU Python/NumPy restoration')
    return dict(status='COMPLETE_CURRENT_CPU_METRICS_NUMERICS_NOT_NEURAL_RUNTIME_ADMISSION',counts=copy.deepcopy(N.COUNTS),
        current_worker_new_generation_root_calls=0,current_worker_new_risk_root_calls=0,current_worker_new_model_calls=0,
        carried_generation_root_calls=24000,carried_risk_root_calls=768,current_worker_new_metric_producers=20,current_worker_JSON_consumers=1,
        original_decision=decision,CPU_exit_receipts=ctx.cpu_exit_receipts,current_CPU_RNG_restored=True,NumPy_error_flags_restored=True,
        torch_imported=False,updates=0,VJPs=0,checkpoint_reads=0,source_risk_phase_RNG_restored=None,
        all_failed_neural_flags='UNKNOWN_PRESERVED',whole_study_runtime_admission='NOT_CERTIFIED',quality_rules_changed=False,default_promotion=False)
