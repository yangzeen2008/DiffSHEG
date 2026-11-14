"""Finish risk/physical scoring from this task's complete immutable all30.

No sampler is invoked again. Original numerical risk and score bodies are kept;
their whole-comparison counters explicitly carry the observed 24000 calls.
"""
import ast
import copy
from pathlib import Path
import types

from assets import c010_antithetic_full_pair_once_lan_v4 as V
from assets import c010_antithetic_full_evaluation_scope_v1 as E
from assets import c010_saved_endpoint_evaluation_runtime_v1 as R
from assets import c010_completed_training_evaluation_scope_v1 as S
from utils import c010_auxiliary_bundle_prepare_v1 as C

ROOT=Path(__file__).resolve().parents[1]
GENERATION_FAMILY=ROOT/'logs/c010_completed_training_evaluation_real_LAN_20261108_once_v1'


def manifest(protocol,pid):
    result=S.completed_training_manifest(protocol,pid)
    origin=protocol['completed_generation_origin']
    V.require(origin['family']==str(GENERATION_FAMILY)
              and Path(origin['generation_packet']['path'])==GENERATION_FAMILY/'evaluation/generation_complete.json'
              and origin['completed_root_calls']==24000 and origin['risk_root_calls']==0,
              'Only this task complete all30 and untouched risk grid')
    result['read_only_files'].append(dict(origin['generation_packet'],readers=['worker']))
    for row in origin['captures']:
        path=Path(row['path']).resolve()
        V.require(path.parent==GENERATION_FAMILY/'evaluation/captures' and path.suffix=='.npz'
                  and 0<row['bytes']<=1<<20,'Exact previous current-generation capture')
        result['read_only_files'].append(dict(row,readers=['worker']))
    V.require(len(origin['captures'])==30 and len({r['path'] for r in origin['captures']})==30,'Thirty unique bound captures')
    return result


class EvaluationIO(S.EvaluationIO):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.rules['reused_generation_origin.json']=dict(kind='json',cap=1<<20,writers=['worker'],mode='create_once')


class EvaluationContext(S.EvaluationContext):
    authorize=E.clone(E.EvaluationContext.authorize,current_manifest=manifest)
    install_io=E.clone(E.EvaluationContext.install_io,EvaluationIO=EvaluationIO)

    def __init__(self,grant,**kwargs):
        super().__init__(grant,**kwargs)
        caps=self.protocol['continuation_phase_caps']
        V.require(0<caps['SETUP']<180 and 0<caps['GENERATE_ALL30']<2400,'No setup/generation budget renewal')
        self.effective_phases=tuple((name,caps.get(name,seconds)) for name,seconds in R.PHASES)
        if self.role=='worker':
            self.phase_deadline=min(self.protocol['continuation_issued']+caps['SETUP'],self.grant['worker_active_deadline'])

    def enter_phase(self,name):
        self.authorize()
        V.require(self.phase_deadline is None or self.clock()<self.phase_deadline,'No expired-phase renewal')
        return E.clone(R.Context.enter_phase,time=self._clock_module,PHASES=self.effective_phases)(self,name)


class EvaluationServices(S.EvaluationServices):
    def _initialize_owned(self,grant,*,identity=None):
        self.context=EvaluationContext(grant,identity=identity);self.context.install_io()
        a=grant['attestation'];self.current_worker_identity=dict(pid=a['subject_pid'],create_time=a['subject_create_time'])
        self.helper_bindings=copy.deepcopy(self.context.protocol['helper_bindings'])
        return self


def reuse_completed_generation(backend,endpoints):
    """Opaque SHA-authenticated copy; no tensor/array deserialization or draws."""
    from utils import c010_auxiliary_bundle_real_backend_v1 as B
    backend._phase('GENERATE_ALL30')
    origin=backend.context.protocol['completed_generation_origin']
    packet=V.bound_json(origin['generation_packet'])
    V.require(packet['model_calls']==packet['generation_model_calls']==24000
              and packet['training_model_calls']==packet['label_payload_reads']==0,
              'Original observed generation counters, never fabricated fresh calls')
    C.check_generation_barrier(packet['receipts'])
    expected={r['path']:r for r in origin['captures']}
    receipts=[];captures={}
    V.require(backend.model_calls==backend.generation_model_calls==backend.training_model_calls==0,
              'Fresh scoring worker has not queried a model')
    for source in packet['receipts']:
        backend._check()
        V.require(source['file']==expected[source['file']['path']], 'Immutable same-task capture binding')
        path=B.read_bound(source['file']);raw=path.read_bytes()
        V.require(len(raw)==source['file']['bytes']<=1<<20,'Bounded opaque current capture')
        target=backend.out/'captures'/(source['case_id']+'_'+source['track']+'.npz')
        target.parent.mkdir(exist_ok=True)
        with target.open('xb') as stream:stream.write(raw)
        row=copy.deepcopy(source);row['file']=dict(source['file'],path=str(target))
        V.require(B.file_hash(target)==source['file']['sha256'],'Exact prediction bytes, not a new observation')
        receipts.append(row);captures[row['case_id'],row['track']]=row['file']
        backend._save_json('captures/'+row['case_id']+'_'+row['track']+'.json',row)
    # These are cumulative comparison counters. Fresh generation forwards are
    # zero; current risk hook increments, evidence and terminal provenance are
    # reported separately from the carried generation observation.
    backend.model_calls=backend.generation_model_calls=24000
    backend.carried_generation_root_calls=24000
    backend.fresh_generation_root_calls=0
    backend._save_json('reused_generation_origin.json',dict(origin=origin,
        carried_observed_generation_root_calls=24000,new_generation_root_calls=0,new_training_updates=0,
        prediction_bytes_unchanged=True,repeat_measurement=False))
    backend._save_json('generation_complete.json',dict(receipts=receipts,model_calls=24000,
        training_model_calls=0,generation_model_calls=24000,label_payload_reads=0,
        counting_origin='CARRIED_SAME_TASK_REAL_GENERATION',generation_origin=origin['generation_packet']))
    return receipts,captures


def _generation_facade(original):
    facade=types.SimpleNamespace(**vars(original))
    facade.RealBackend=types.SimpleNamespace(_generate=reuse_completed_generation,
        _scoring_bundles=original.RealBackend._scoring_bundles)
    return facade


def evaluation_port():
    original=V.evaluation_port()
    # The sole added seam redirects the producer; every numerical risk/score,
    # all30 barrier, commit hash and endpoint selection body remains original.
    tree=ast.parse(Path(V.P.__file__).read_text(encoding='utf-8'))
    method=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluation_stage_body'))
    imports=[i for i,n in enumerate(method.body) if isinstance(n,ast.ImportFrom)
             and n.module=='utils' and any(a.name=='c010_auxiliary_bundle_real_backend_v1' and a.asname=='B' for a in n.names)]
    V.require(len(imports)==1,'One original generation backend import seam')
    insert=imports[0]+1
    method.body[insert:insert]=ast.parse('B = generation_facade(B)').body
    positions=[i for i,n in enumerate(method.body) if isinstance(n,ast.Assign)
               and ast.dump(n.value)==ast.dump(ast.parse('CurrentEvaluation(spec, context)',mode='eval').body)]
    V.require(len(positions)==1,'One evaluator restoration observer')
    index=positions[0]+1
    method.body[index:index]=ast.parse('context.backend = backend\nrestoration_observer(backend)').body
    masked=copy.deepcopy(method);del masked.body[index:index+2];del masked.body[insert:insert+1]
    pristine=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='evaluation_stage_body')
    V.require(ast.dump(masked)==ast.dump(pristine),'Original risk, physical math and quality gates unchanged')
    namespace=dict(vars(V.P),generation_facade=_generation_facade,
                   restoration_observer=V.restoration_observer,compile_private_cold_type=V.platform_cold_type)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),
                 '<same-task-complete-generation-original-risk-score>','exec'),namespace)
    return namespace['evaluation_stage_body']
