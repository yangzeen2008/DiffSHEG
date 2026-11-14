"""Finish the same matched-exposure panel from its complete current all30.

No training or sampler is reachable. Old failed evaluation and its UNKNOWN
host-state terminal remain immutable; a new worker witnesses only itself.
"""
import ast
import copy
from pathlib import Path

from assets import c010_matched_exposure_evaluation_scope_v1 as E
from assets import c010_matched_exposure_evaluation_math_v1 as N
from assets import c010_matched_exposure_training_v1 as T
from assets.c010_matched_exposure_carried_metric_io_v1 import CarriedMetricIO
from assets import c010_completed_generation_scoring_scope_v1 as G
from assets import c010_saved_endpoint_evaluation_runtime_v1 as R

ROOT=Path(__file__).resolve().parents[1]
SOURCE_FAMILY=ROOT/'logs/c010_matched_exposure_real_LAN_20261108_once_v1'


def manifest(protocol,writer_pid):
    origin=protocol['completed_training_origin'];generation=protocol['completed_generation_origin']
    T.require(origin['family']==str(SOURCE_FAMILY)
        and Path(origin['closure']['path'])==SOURCE_FAMILY/'training_closure.json'
        and generation['family']==str(SOURCE_FAMILY)
        and Path(generation['generation_packet']['path'])==SOURCE_FAMILY/'evaluation/generation_complete.json',
        'Only this same completed matched-exposure training and generation')
    source=copy.deepcopy(protocol);source.update(family=str(SOURCE_FAMILY),family_root=str(SOURCE_FAMILY))
    result=E.manifest(source,writer_pid)
    result.update(family=protocol['family'],family_root=protocol['family_root'],protocol_sha256=E.E.digest(protocol))
    result['read_only_files'].append(dict(generation['generation_packet'],readers=['worker']))
    T.require(len(generation['captures'])==30 and len({r['path'] for r in generation['captures']})==30,
              'Exact thirty current, immutable opaque prediction files')
    for row in generation['captures']:
        path=Path(row['path'])
        T.require(path.parent==SOURCE_FAMILY/'evaluation/captures' and path.suffix=='.npz' and row['bytes']<=1<<20,
                  'Current all30 capture provenance, no other historical output')
        result['read_only_files'].append(dict(row,readers=['worker']))
    result['carried_current_E9_metric_bindings']={
        'metrics/'+row['case_id']+'_E9.json':copy.deepcopy(row['binding'])
        for row in protocol['material_origin']['baseline']['metrics']}
    result['read_only_files']=list({str(Path(r['path']).resolve()):r for r in result['read_only_files']}.values())
    return result


class EvaluationContext(E.EvaluationContext):
    authorize=T.clone(E.EvaluationContext.authorize,current_manifest=manifest)
    install_io=T.clone(E.E.EvaluationContext.install_io,EvaluationIO=CarriedMetricIO)

    def __init__(self,grant,**kwargs):
        super().__init__(grant,**kwargs)
        caps=self.protocol['continuation_phase_caps']
        T.require(0<caps['SETUP']<180 and 0<caps['GENERATE_ALL30']<2400,'No setup or generation time renewal')
        self.effective_phases=tuple((name,caps.get(name,seconds)) for name,seconds in R.PHASES)
        if self.role=='worker':
            self.phase_deadline=min(self.protocol['continuation_issued']+caps['SETUP'],self.grant['worker_active_deadline'])

    def enter_phase(self,name):
        self.authorize()
        T.require(self.phase_deadline is None or self.clock()<self.phase_deadline,'No expired-phase renewal')
        return T.clone(R.Context.enter_phase,time=self._clock_module,PHASES=self.effective_phases)(self,name)


class EvaluationServices(E.EvaluationServices):
    def _initialize_owned(self,grant,*,identity=None):
        self.context=EvaluationContext(grant,identity=identity);self.context.install_io()
        a=grant['attestation'];self.current_worker_identity=dict(pid=a['subject_pid'],create_time=a['subject_create_time'])
        self.helper_bindings=copy.deepcopy(self.context.protocol['helper_bindings'])
        return self


def reuse_current_all30(backend,material):
    T.require(not hasattr(backend,'carried_E9'),'Initialize only current completed-generation carry')
    backend.carried_E9=dict(receipts=[],captures={},jobs=[],metrics=[],baseline=copy.deepcopy(material['baseline']),scoring_inputs_installed=False)
    receipts,captures=G.reuse_completed_generation(backend,backend.saved_endpoints)
    for row in receipts:backend.context.io.seal_file(row['file']['path'])
    backend.context.io.unlock_generation_inputs(receipts)
    backend.current_generation_unlock=backend.context.io.current_unlock
    T.require(backend.fresh_generation_root_calls==0 and backend.carried_generation_root_calls==24000,
              'No new sampling, noise redraw or baseline recomputation')
    return receipts,captures


def evaluation_port():
    node=ast.parse(Path(N.__file__).read_text('utf-8'))
    method=copy.deepcopy(next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='evaluation_stage'))
    original=copy.deepcopy(method)
    cls=next(n for n in ast.walk(method) if isinstance(n,ast.ClassDef) and n.name=='Current')
    generated=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_generate')
    old_body=copy.deepcopy(generated.body)
    generated.body=ast.parse('return reuse_current_all30(self,material)').body
    masked=copy.deepcopy(method)
    mcls=next(n for n in ast.walk(masked) if isinstance(n,ast.ClassDef) and n.name=='Current')
    next(n for n in mcls.body if isinstance(n,ast.FunctionDef) and n.name=='_generate').body=old_body
    T.require(ast.dump(original)==ast.dump(masked),'Only producer dispatch changed; risk, metrics, all30 and original JSON math unchanged')
    method.name='_remaining_body'
    namespace=dict(vars(N),reuse_current_all30=reuse_current_all30)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),'<matched-exposure-finish-current-all30>','exec'),namespace)
    return namespace['_remaining_body']


def run_remaining(services,endpoints,family,material):
    result=evaluation_port()(services,endpoints,family,material)
    result.update(status='COMPLETE_MATCHED_EXPOSURE_REMAINING_NUMERICS_NOT_RUNTIME_ADMISSION',
        complete_study_new_evaluation_root_calls=result.pop('actual_new_evaluation_root_calls'),
        complete_study_prior_E9_evaluation_root_calls=result.pop('carried_evaluation_root_calls'),
        current_worker_new_generation_root_calls=0,current_worker_carried_generation_root_calls=24000,
        current_worker_new_risk_root_calls=512,prior_E9_carried_risk_root_calls=256,
        current_worker_new_model_calls=512,current_worker_new_metric_producers=20,current_worker_new_JSON_consumers=1,
        past_generation_worker_host_RNG_flags='UNKNOWN_NO_SUCCESS_TERMINAL_PRESERVED',
        old_neural_final_RNG_flags='UNKNOWN_PRESERVED',whole_study_runtime_admission='NOT_CERTIFIED')
    return result
