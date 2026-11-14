"""Attach one verified envelope field to an already computed C7 decision.

No evaluator, model, file reader or score calculation. Raw decisions stay
unchanged; producer authentication and quality limitations are not upgraded.
"""
import copy


def attach_evidence_origin(decision, manifest):
    if decision.get('schema')!='c010_C7_full_quality_decision_v1':
        raise ValueError('Original complete C7 decision required')
    if manifest.get('schema')!='c010_C7_quality_consumer_manifest_v1' or manifest.get('origin')!='prospective_capture':
        raise ValueError('Bound original prospective C7 consumer manifest required')
    if decision.get('decision')=='INCOMPLETE_EVIDENCE_STOP' or decision.get('errors'):
        raise ValueError('Cannot complete metadata for incomplete numerical evidence')
    if 'evidence_origin' in decision and decision['evidence_origin']!=manifest['origin']:
        raise ValueError('Conflicting origin cannot be overwritten')
    result=copy.deepcopy(decision)
    result['evidence_origin']=manifest['origin']
    return result
