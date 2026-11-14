"""Build exactly one complete executable contract from current provenance only."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import secrets
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets.c010_checkpoint_half_switch_once_lan_v1 import binding,save,CAPS,PREP,OUT
from assets import c010_checkpoint_half_switch_math_v1 as M


def main():
    M.require(not PREP.exists(),'One frozen preparation root, never overwrite')
    old_root=ROOT/'logs/c010_matched_exposure_last_CPU_20261108_v4'
    definition=json.loads((old_root/'definition.json').read_text('utf-8'))
    evidence=old_root/'completed_evidence/evaluation'
    fetched=json.loads((old_root/'analysis/fetched_evidence_bindings.json').read_text('utf-8'))
    remote_by_local={str(Path(row['local']).resolve()):row['remote'] for row in fetched}
    metric_index=json.loads((evidence/'metric_only_result.json').read_text('utf-8'))
    gen_binding=remote_by_local[str((evidence/'generation_complete.json').resolve())]
    # Metadata receipts contain hashes, not numerical predictions. Their payload
    # bytes are authenticated on the remote, without local array deserialization.
    generation=json.loads((evidence/'generation_complete.json').read_text('utf-8'))
    metrics=[]
    for row in metric_index['cases']:
        if row['track'] not in ('E9','A_nine'):continue
        match=next(x['remote'] for x in fetched if x['remote']['path']==row['path'])
        M.require(match['sha256']==row['sha256'],'Current complete metric lineage')
        metrics.append(dict(case_id=row['case_id'],track=row['track'],binding=match))
    jobs=json.loads((evidence/'scoring_jobs.json').read_text('utf-8'))['jobs']
    jobs=[x for x in jobs if x['track'] in ('E9','A_nine')]
    M.require(len(metrics)==len(jobs)==20,'Both exact current baseline panels')
    proposal=ROOT/'logs/c010_checkpoint_switch_design_JSON_20261108_v1/proposal.json'
    p=json.loads(proposal.read_text('utf-8'))
    M.require(p['workload']['new_generation_root_calls']==16000 and p['workload']['new_risk_root_calls']==0
        and p['proposed_limits']['total_research_seconds']==2700 and sum(CAPS.values())==2700,'Frozen full design')
    endpoints=dict(E=copy.deepcopy(p['endpoints']['E9']),A={k:p['endpoints']['I'][k] for k in ('path','bytes','sha256')})
    model_sha=dict(E='47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5',A=p['endpoints']['I']['model_sha256'])
    spec=copy.deepcopy(definition['evaluation_definition']['backend_spec_template'])
    new_sources=['assets/c010_checkpoint_half_switch_math_v1.py','assets/c010_checkpoint_half_switch_once_lan_v1.py',
                 'assets/verify_c010_checkpoint_half_switch_v1.py','assets/prepare_c010_checkpoint_half_switch_v1.py',
                 'tools/lan-training-setup/Run-Checkpoint-Half-Switch-v1.py']
    source_bindings=copy.deepcopy(definition['source_bindings'])
    for name in new_sources:
        ast.parse((ROOT/name).read_text('utf-8'));source_bindings[name]=binding(ROOT/name)['sha256']
    origin=definition['completed_scoring_origin']
    inputs=[];gated=[]
    def add(row,gate=False):
        inputs.append({k:row[k] for k in ('path','bytes','sha256')})
        if gate:gated.append(row['path'])
    for name in source_bindings:add(binding(ROOT/name))
    for key in ('original_protocol','original_config','source_archive','generation_features','source_registry','metric_producer','fixed_risk_definition'):
        add(spec[key])
    add(spec['loss_labels'],True)
    for row in definition['evaluation_definition']['io_manifest_template']['read_only_files']:
        if row['path'].endswith('.npy'):add(row)
    # Additional unchanged statistics sidecars already moved for the accepted
    # parent restore are from the existing training definition, not recomputed.
    stats=ROOT/'logs/c010_lan_offline_delivery_20261107_v1'
    for name in ('delivery_state_v4.json',):
        if (stats/name).exists():
            state=json.loads((stats/name).read_text('utf-8'))
            # The original four NPY paths are the arrays read in inference;
            # extra statistics metadata JSON is never a license to infer raw M2.
    for row in endpoints.values():add(row)
    add(gen_binding);add(binding(proposal))
    for row in generation['receipts']:
        if row['track'] in ('E9','A_nine'):add(row['file'])
    for row in jobs:
        for key in ('bundle','metadata'):add(row[key],True)
    for row in metrics:add(row['binding'],True)
    for row in origin['risk_parts']:add(row,True)
    for row in origin['risk_bindings'].values():add(row,True)
    registry=json.loads(Path(spec['source_registry']['path']).read_text('utf-8'))
    for row in registry['sources']:add(row['source_binding'])
    decision_binding=remote_by_local[str((evidence/'quality_decision/index.json').resolve())]
    add(decision_binding,True)
    # The immediately preceding scalar contract carries the existing cumulative
    # declared families. Add this one family, never give each family32GiB.
    previous=json.loads((ROOT/'logs/c010_prefix_risk_summary_CPU_20261108_v1/plan.json').read_text('utf-8'))
    families=list(dict.fromkeys(str(Path(x).resolve()) for x in previous['shared_family_roots']+definition['shared_family_roots']+[str(PREP),str(ROOT/'.lan-runtime/checkpoint_half_switch_v1')]))
    families=[x for x in families if not any(Path(x)!=Path(y) and Path(x).is_relative_to(Path(y)) for y in families)]
    bindings=list({x['path']:x for x in inputs}.values())
    plan=dict(schema='c010_checkpoint_half_switch_once_v1',status='FROZEN_HALF_SWITCH_EXECUTABLE_CLOSURE',nonce=secrets.token_hex(24),
        proposal=binding(proposal),source_bindings=source_bindings,spec=spec,endpoints=endpoints,model_SHA=model_sha,
        helper_bindings=definition['evaluation_definition']['helper_bindings'],
        archived_source_names=definition['evaluation_definition']['io_manifest_template']['archived_source_names'],
        carry_generation=gen_binding,carry_jobs=jobs,carry_metrics=metrics,
        risk_parts=origin['risk_parts'],risk_rows_digest=json.loads((old_root/'partial_metrics_proof.json').read_text('utf-8'))['risk_row_canonical_sha256'],
        original_risk_completion=definition['complete_risk_proof'],
        carried_decision=dict(binding=decision_binding,comparison='A_vs_E9',scientific_roles='AA_vs_EE',decision='REGRESSION_STOP',recomputed=False),
        primary_metric_path=['native173','amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/left_arm'],
        policy_ids={track:hashlib.sha256(json.dumps(dict(endpoints=endpoints,outer_policy=track,steps=50,cut=25,all_four_stages_same_model=True),sort_keys=True).encode()).hexdigest() for track in M.TRACKS},
        allowed_inputs=bindings,gated_inputs=sorted(set(gated)),shared_family_roots=families,
        new_delivery_sources=new_sources+[str(proposal.relative_to(ROOT)).replace('\\','/')],
        total_research_cap=2700,phase_caps=CAPS,separate_preparation_transfer_cap=180,remaining_wall_seconds=2730,
        limits=p['proposed_limits'],single_attempt=True,automatic_retry=False,old_budget_reused=False,
        research_host='192.168.50.158',host_identity='WIN-V3J7UIJ7742/Administrator',
        ED25519='SHA256:U3foVZA/I/RNhdkDI5Ki65naleftykBetPMzZb6YjgQ',
        quality_math_changed=False,default_promotion=False,activation=False,extra_training_updates=0)
    PREP.mkdir();save(PREP/'plan.json',plan)
    controller_spec=importlib.util.spec_from_file_location('controller',ROOT/new_sources[-1])
    controller=importlib.util.module_from_spec(controller_spec);controller_spec.loader.exec_module(controller)
    with (PREP/'launch.ps1').open('xb') as f:f.write(controller.script().encode('utf-8-sig'))
    print(json.dumps(dict(status=plan['status'],sources=len(source_bindings),allowed_inputs=len(bindings),new_generation_calls=16000,new_risk_calls=0,activation=False)))


if __name__=='__main__':main()
