"""Independent CE2 candidate identity and fail-closed single-attempt admission.

This change freezes a DISABLED candidate and creates no authorization. A future
human-started version needs enabled flags AND an explicit bound authorization;
changing flags alone neither authorizes nor starts a worker.
"""
import copy
from pathlib import Path

from utils.c010_ce_contract import load_contract as historical,protocol_sha,TERMS
from utils.c010_original_endpoint_driver import RECIPES,tasks,require
from utils.c010_arm_screen_gate import read_json
from utils.c010_es_owned_process import file_binding,bounded_json

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'logs/c010_ce2_candidate_20261025/candidate_protocol_v1.json'
SCHEMA='c010_ce2_original_vs_endpoint_protocol_v1'
CORE_FIELDS=('parent','optimizer','residual','data','limits','control_monitor','quality','recipes',
             'field_cap','updates_per_recipe','endpoint_step','head_snapshot_steps','original_terms','equal_compute_claimed')


def load_candidate(path=None):
    selected=PROTOCOL if path is None else Path(path)
    p=read_json(selected);base=historical()
    require(p['protocol_file']==str(selected.resolve()),'Explicit CE2 protocol file identity')
    require(p['schema']==SCHEMA and p['historical_protocol_sha256']==protocol_sha(base),'CE2 independent protocol lineage')
    require(all(p[k]==base[k] for k in CORE_FIELDS),'CE2 must preserve reviewed science, sources and stop bounds')
    require(all(type(p[k]) is bool for k in ('execution_enabled','execution_ready','training_authorized')),'Typed admission flags')
    require(sum(t.field_cap for t in tasks(p))==153824 and p['recipes']==list(RECIPES),'CE2 ledger')
    return p


def require_start(plan=None,authorization=None):
    p=load_candidate() if plan is None else plan
    require(p==load_candidate(p['protocol_file']),'Exact CE2 candidate required')
    require(p['execution_enabled'] is p['execution_ready'] is p['training_authorized'] is True,
            'CE2 candidate disabled: no token, model, worker or optimizer start admitted')
    require(type(authorization) is dict,'Separate explicit single-attempt user authorization required; flags alone do not admit')
    path=Path(authorization['path'])
    require(path.suffix.lower()=='.json' and authorization['bytes']<=65536 and file_binding(path)==authorization,
            'Bounded CE2 authorization bytes required')
    a=read_json(path)
    require(a['schema']=='c010_ce2_explicit_start_authorization_v1' and a['protocol_sha256']==protocol_sha(p)
            and a['source']=='direct_user_message' and a['intent']=='start_one_CE_comparison'
            and type(a['user_instruction']) is str and bool(a['user_instruction'].strip()),'Exact current user-start scope required')
    require(a['field_cap']==153824 and a['updates_per_recipe']==8 and a['limits']==p['limits']
            and a['allow_retry'] is a['allow_extension'] is False and type(a['attempt_id']) is str and bool(a['attempt_id']),
            'Authorization cannot change budget or permit retries')
    return a


def claim_start(plan,authorization):
    a=require_start(plan,authorization)
    claim=Path(authorization['path']).with_name(Path(authorization['path']).name+'.used.json')
    bounded_json(claim,dict(schema='c010_ce2_single_attempt_claim_v1',authorization=authorization,
                           protocol_sha256=protocol_sha(plan),attempt_id=a['attempt_id'],retry_allowed=False))
    return file_binding(claim)


def source_checks(plan):
    require(plan==load_candidate(plan['protocol_file']),'Exact CE2 source inventory')
    for b in plan['source_bindings']:require(file_binding(b['path'])==b,'CE2 source changed: '+b['path'])


def candidate_from_history(bindings,protocol_file=PROTOCOL):
    base=historical();p=copy.deepcopy(base)
    p.update(schema=SCHEMA,status='CE2_VERSIONED_CANDIDATE_IMPLEMENTED_DISABLED',
             historical_protocol_sha256=protocol_sha(base),execution_enabled=False,execution_ready=False,
             training_authorized=False,owner_scorer_sealed_assembly_complete=False,
             prospective_receipt_implementation_present=True,protocol_file=str(Path(protocol_file).resolve()),
             real_capture_adapter_executed=False,executable_entrypoint=str(ROOT/'assets/c010_ce2_owner_v1.py'),
             source_namespace_policy='CE2 protocol/evidence/stages/completion; frozen physical and comparison rules preserved',
             authorization_policy='separate bound direct-user single-attempt start; no authorization created by preparation',
             queued_actions=[])
    merged={b['path']:b for b in base['source_bindings']}
    merged.update({b['path']:b for b in bindings});p['source_bindings']=list(merged.values())
    return p
