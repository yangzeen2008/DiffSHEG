"""Prepare exactly one unlaunched full crossover closure, metadata only."""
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
from assets import c010_cold_state_crossover_once_lan_v1 as E
from assets import c010_cold_state_crossover_math_v1 as M


def main():
    M.require(not E.PREP.exists() and not E.OUT.exists(),'Independent once preparation; no overwrite')
    old_path=ROOT/'logs/c010_half_switch_json_closure_CPU_20261108_v2/plan.json'
    old=json.loads(old_path.read_text('utf-8'))
    proposal=ROOT/'logs/c010_cold_state_crossover_design_JSON_20261109_v1/proposal.json'
    p=json.loads(proposal.read_text('utf-8'))
    M.require(p['new_actual_workload']['neural_root_calls']==24000 and p['physical_evaluation']['total_cost_rows']==17340
        and p['execution_enabled'] is False and p['budget_issued'] is False,'Exact admitted unissued design')
    def local_metadata(relative,expected):
        raw=(ROOT/relative).read_bytes()
        M.require(len(raw)==expected['bytes'] and hashlib.sha256(raw).hexdigest()==expected['sha256'],'Authenticated local readback metadata')
        return json.loads(raw)
    reference=local_metadata('logs/c010_half_switch_json_closure_CPU_20261108_v2/evidence/generation_complete.json',old['generation_input_binding'])
    carry=local_metadata('logs/c010_matched_exposure_last_CPU_20261108_v4/completed_evidence/evaluation/generation_complete.json',old['carry_generation'])
    sources=dict(old['source_bindings'])
    new=['assets/c010_cold_state_crossover_math_v1.py','assets/c010_cold_state_crossover_once_lan_v1.py',
         'assets/prepare_c010_cold_state_crossover_v1.py','assets/verify_c010_cold_state_crossover_v1.py',
         'tools/lan-training-setup/Run-Cold-State-Crossover-v1.py']
    for name in new:
        ast.parse((ROOT/name).read_text('utf-8'));sources[name]=E.binding(ROOT/name)['sha256']
    inputs=[];gated=[]
    def add(row,gate=False):
        inputs.append({k:row[k] for k in ('path','bytes','sha256')})
        if gate:gated.append(row['path'])
    for name in sources:add(E.binding(ROOT/name))
    for k in ('original_protocol','original_config','source_archive','generation_features','source_registry','metric_producer'):
        add(old['spec'][k])
    add(old['spec']['loss_labels'],True)
    for row in old['allowed_inputs']:
        if row['path'].endswith('.npy'):add(row)
    for row in old['endpoints'].values():add(row)
    add(old['carry_generation']);add(old['generation_input_binding']);add(E.binding(proposal));add(E.binding(old_path))
    for row in carry['receipts']:
        if row['track']=='E9':add(row['file'])
    for row in reference['receipts']:
        if row['track']=='AE':add(row['file'])
    metrics=[x for x in old['carry_metrics'] if x['track']=='E9']
    jobs=[x for x in old['carry_jobs'] if x['track']=='E9']
    M.require(len(metrics)==len(jobs)==10,'Exact EE-only carry')
    for row in jobs:
        for k in ('bundle','metadata'):add(row[k],True)
    for row in metrics:add(row['binding'],True)
    registry=json.loads(Path(old['spec']['source_registry']['path']).read_text('utf-8'))
    for row in registry['sources']:add(row['source_binding'])
    bindings=list({r['path']:r for r in inputs}.values())
    families=list(dict.fromkeys(old['shared_family_roots']+[str(E.PREP),str(ROOT/'.lan-runtime/cold_state_crossover_v1')]))
    families=[x for x in families if not any(Path(x)!=Path(y) and Path(x).is_relative_to(Path(y)) for y in families)]
    spec=copy.deepcopy(old['spec']);spec['owner_budget']['generation_seconds']=1680;spec['owner_budget']['score_seconds']=600
    plan=dict(schema='c010_cold_state_crossover_once_v1',status='FROZEN_COLD_STATE_CROSSOVER_EXECUTABLE_CLOSURE',
        nonce=secrets.token_hex(24),proposal=E.binding(proposal),source_bindings=sources,spec=spec,
        endpoints=old['endpoints'],model_SHA=old['model_SHA'],helper_bindings=old['helper_bindings'],
        archived_source_names=old['archived_source_names'],carry_generation=old['carry_generation'],
        reference_generation=old['generation_input_binding'],carry_jobs=jobs,carry_metrics=metrics,
        cold_metric_fields=['amplitude_absolute_error/block/'+span+'/gesture_pairwise_rms_radians/left_arm' for span in ('0:10','10:20','20:30')],
        policy_ids={track:M.facade().digest(dict(design=E.binding(proposal),alias=M.ALIASES[track],endpoints=old['endpoints'])) for track in M.TRACKS},
        allowed_inputs=bindings,gated_inputs=sorted(set(gated)),shared_family_roots=families,
        new_delivery_sources=new+[str(proposal.relative_to(ROOT)).replace('\\','/')],
        limits=p['proposed_limits'],total_research_cap=2700,phase_caps=E.CAPS,separate_preparation_transfer_cap=180,
        remaining_wall_seconds=2730,single_attempt=True,automatic_retry=False,old_budget_reused=False,
        research_host=p['research_host'],host_identity=p['host_identity'],ED25519=p['ED25519'],
        quality_math_changed=False,default_promotion=False,activation=False,extra_training_updates=0,
        workload=p['new_actual_workload'],aliases=M.ALIASES)
    E.PREP.mkdir();E.save(E.PREP/'plan.json',plan)
    loader=importlib.util.spec_from_file_location('cold_controller',ROOT/new[-1])
    controller=importlib.util.module_from_spec(loader);loader.loader.exec_module(controller)
    with (E.PREP/'launch.ps1').open('xb') as f:f.write(controller.script().encode('utf-8-sig'))
    print(json.dumps(dict(status=plan['status'],new_calls=24000,sources=len(sources),activation=False)))

if __name__=='__main__':main()
