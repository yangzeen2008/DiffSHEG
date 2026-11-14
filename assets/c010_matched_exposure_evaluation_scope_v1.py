"""Independent matched-exposure evaluation roles and original IO constraints.

No owner/contract issuer or activation. Old consumed protocols are never used.
"""
import ast
import copy
import os
from pathlib import Path
import types

from assets import c010_antithetic_full_evaluation_scope_v1 as E
from assets import c010_antithetic_full_pair_once_lan_v4 as V
from assets.c010_completed_training_evaluation_scope_v1 import _apply_single_open
from assets.c010_matched_exposure_training_v1 import SHORT_LIMITS, clone, require
from assets.c010_matched_exposure_evaluation_math_v1 import NEW_TRACKS, COUNTS
from utils import c010_auxiliary_bundle_prepare_v1 as C


def constant_clone(function, replacements, *, globals_changes=None):
    """Only scope/schema/quota constants; never used on numerical methods."""
    def code(c):
        values=[]
        for item in c.co_consts:
            if isinstance(item,types.CodeType):
                values.append(code(item))
            elif type(item) in (int,str) and item in replacements:
                values.append(replacements[item])
            else:
                values.append(item)
        return c.replace(co_consts=tuple(values))
    fn=types.FunctionType(code(function.__code__),dict(function.__globals__,**(globals_changes or {})),
        function.__name__,function.__defaults__,function.__closure__)
    fn.__kwdefaults__=copy.copy(function.__kwdefaults__)
    return fn


SCHEMA_REPLACEMENTS={
    'c010_full_pair_evaluation_scope_v1':'c010_matched_exposure_evaluation_scope_v1',
    'c010_full_pair_evaluation_permit_v1':'c010_matched_exposure_evaluation_permit_v1',
    'c010_full_pair_evaluation_grant_v1':'c010_matched_exposure_evaluation_grant_v1',
    10800:7200,
}

_base_gate=constant_clone(E.closed_gate,SCHEMA_REPLACEMENTS,globals_changes={'FULL_LIMITS':SHORT_LIMITS})


def closed_gate(protocol,permit):
    _base_gate(protocol,permit)
    require(protocol['new_counts']==COUNTS and protocol['historical_training_counts']==dict(training_model_calls=240,optimizer_updates=60),
            'Exact new training and carried versus new complete evaluation counts')
    require(protocol['material_origin']['status']=='COMPLETE_MATCHED_EXPOSURE_BANK_AND_BASELINE_IDENTITIES'
            and protocol['quality_rules_changed'] is False and protocol['default_promotion'] is False,
            'Only authenticated current material and unchanged complete joint quality')


_endpoint_manifest=constant_clone(E.current_manifest,{14:10,755:30,'e014.tar':'update0030.tar'})


def manifest(protocol,writer_pid):
    result=_endpoint_manifest(protocol,writer_pid)
    endpoints=protocol['current_endpoints']
    for slot,scientific in [('I','Expose88'),('AT','Expose99')]:
        e=endpoints[slot]
        require(e['scientific_arm']==scientific and e['estimator']=='independent_double_noise_I'
                and e['fixed_update_endpoint']==30 and e['total_it']==3070,
                'Exact scientific policy and update0030 identity')
    baseline=protocol['material_origin']['baseline']
    for row in baseline['captures']:
        result['read_only_files'].append(dict(row['file'],readers=['worker']))
    gated=set(result['generation_gated_files'])
    # Baseline target-containing bundles and risk scalars obey THIS new all30 gate.
    for job in baseline['jobs']:
        for key in ('bundle','metadata'):
            result['read_only_files'].append(dict(job[key],readers=['worker']))
            gated.add(job[key]['path'])
    for row in baseline['metrics']:
        result['read_only_files'].append(dict(row['binding'],readers=['worker']))
        gated.add(row['binding']['path'])
    for b in baseline['risk_parts']:
        result['read_only_files'].append(dict(b,readers=['worker']))
        gated.add(b['path'])
    result['generation_gated_files']=sorted(gated)
    result['read_only_files']=list({str(Path(b['path']).resolve()):b for b in result['read_only_files']}.values())
    return result


class EvaluationIO(V.PairEvaluationIO):
    def install(self,attestation):
        _apply_single_open(self,attestation)
        return super().install(attestation)


_new_facade=types.SimpleNamespace(**vars(C));_new_facade.TRACKS=NEW_TRACKS
_authorize=constant_clone(E.EvaluationContext.authorize,SCHEMA_REPLACEMENTS,
    globals_changes=dict(closed_gate=closed_gate,current_manifest=manifest))


class EvaluationContext(V.PairEvaluationContext):
    authorize=_authorize
    install_io=clone(E.EvaluationContext.install_io,EvaluationIO=EvaluationIO)
    # Only current20 physical children need to finish before the JSON child.
    # The unchanged JSON mathematical consumer still requires all30 metrics.
    spawn_role=clone(E.EvaluationContext.spawn_role,C=_new_facade,transport=V.captured_CPU_transport)


class EvaluationServices(V.PairEvaluationServices):
    def _initialize_owned(self,grant,*,identity=None):
        self.context=EvaluationContext(grant,identity=identity);self.context.install_io()
        a=grant['attestation']
        self.current_worker_identity=dict(pid=a['subject_pid'],create_time=a['subject_create_time'])
        self.helper_bindings=copy.deepcopy(self.context.protocol['helper_bindings'])
        return self


_protocol=constant_clone(E.protocol_from_definition,
    SCHEMA_REPLACEMENTS | {6020:240,1510:60},globals_changes={'FULL_LIMITS':SHORT_LIMITS})


def protocol_from_definition(definition,*,family,family_root,endpoints,saved_endpoints_binding,
        training_closure_binding,owner_started,worker_active_started,nonce,material):
    p=_protocol(definition,family=family,family_root=family_root,endpoints=endpoints,
        saved_endpoints_binding=saved_endpoints_binding,training_closure_binding=training_closure_binding,
        owner_started=owner_started,worker_active_started=worker_active_started,nonce=nonce,formal_start_authorized=True)
    p.update(material_origin=copy.deepcopy(material),new_counts=copy.deepcopy(COUNTS))
    return p


def decision_consumer(context):
    """Original whole JSON consumer; only its nested root/output admission fixed."""
    from assets.c010_current_complete_metrics_decision_once_v1 import adapted_consumer
    context.authorize()
    require(context.role=='decision_consumer','Independent JSON-only child role')
    Consumer=adapted_consumer(context.root,context.root,lambda consumer:context.check())
    consumer=Consumer(context.root)
    return consumer.run()
