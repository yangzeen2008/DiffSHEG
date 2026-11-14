"""Freeze an inference-only design using an already trained E140 field.

Metadata/source reads only: no checkpoint payload, model, tensor, target,
optimizer, synthetic interface tests or launcher. Historical STOPs stay intact.
"""
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require

OLD=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1'
CKPT=ROOT/'checkpoints/beat/beat_FM_aa_principal_v5_hand_field_preservation_gesture_only_remote_v1'
PANEL=ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'
OUT=ROOT/'logs/c010_frozen_E140_arm_composition_design_20261027'


def read(path):
    require(Path(path).stat().st_size<8<<20,'Small metadata only')
    return json.loads(Path(path).read_text('utf8'))


def main():
    require(not OUT.exists(),'Exclusive new design, no automatic revision loop')
    old=read(OLD/'protocol.json');summary=read(OLD/'summary.json')
    backup=read(CKPT/'backup_verification.json')
    panel=read(PANEL/'enabled_protocol_v1.json')
    records=[ROOT/'paper-workbench/records'/name for name in [
        '2026-09-26-v5-hand-field-remote.md','2026-09-26-v5-hand-history-factorial.md',
        '2026-09-26-v5-hand-history-groups.md','2026-09-26-v5-hand-residual-sequence.md',
        '2026-10-24-c010-arm-residual-reference-contract.md','2026-10-27-c010-diagnostic-route-closeout.md']]
    paths=[Path(__file__),OLD/'protocol.json',OLD/'summary.json',CKPT/'backup_verification.json',
           PANEL/'enabled_protocol_v1.json',ROOT/'utils/c010_arm_dual_executor.py']+records
    bindings=[file_binding(p) for p in paths]
    source=[]
    for rel in ['models/transformer.py','models/flow_matching.py','utils/window_stitching.py','datasets/beat_bvh_layout.py']:
        b=file_binding(ROOT/rel)
        require(b['sha256']==old['source_hashes'][rel],'Historical E140 inference source matches, otherwise stop design')
        source.append(dict(path=rel,historical_sha256=old['source_hashes'][rel],current_binding=b,equal=True))
        bindings.append(b)
    require(summary['status']=='DEVELOPMENT_FAIL_STOP','Original E140 rejection retained')
    require(backup['checkpoint_sha256']=='e6fee009c43e708e5a6edffe5b468474494943d1b3699931d87e036e96ca7a8b',
            'Exact old trained model, no checkpoint choice')
    weight=CKPT/'model/ckpt_e014.tar'
    require(weight.stat().st_size==backup['bytes'],'Existing checkpoint size only, not fresh content authentication')
    names=ast.literal_eval(next(n.value for n in ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf8')).body
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    arm_names={'RShoulder','RArm','RArm1','RHand','LShoulder','LArm','LArm1','LHand'}
    arms=[3*j+k for j,n in enumerate(names) if n in arm_names for k in range(3)]
    require(len(arms)==24 and arms==panel['arm_coordinates'],'Same canonical arm ownership')
    identities=[c['identity'] for c in panel['cases']]
    require(len(identities)==16 and {i['seed'] for i in identities}=={1234,4321},'Entire existing panel')
    old_e9=summary['models']['e9']['rolling']['global'];old_e140=summary['models']['gesture_only']['rolling']['global']
    evidence={k:dict(E9=old_e9[k],E140=old_e140[k]) for k in [
        'arm_pose_rms_deg','arm_jerk_ratio','boundary_arm_jerk_ratio','arm_speed_ratio','arm_excursion_ratio','finger_pose_rms_deg']}
    evidence['arm_jerk_relative_change_percent']=(old_e140['arm_jerk_ratio']/old_e9['arm_jerk_ratio']-1)*100
    OUT.mkdir(exist_ok=False)
    design=dict(schema='c010_frozen_E140_arm_composition_design_v1',
        status='CONDITIONAL_INFERENCE_DESIGN_WORTH_IMPLEMENTING_NOT_EXECUTED',
        scientific_question='Can native E140 arm gains survive an E9-owned independent protected trajectory?',
        repairs_not_unique_training_cause_test=True,
        original_E140_quality_status=summary['status'],historical_evidence=evidence,
        historical_numbers_not_current_panel_prediction=True,
        checkpoint=dict(path=str(weight),historical_sha256=backup['checkpoint_sha256'],bytes=backup['bytes'],
            current_content_read=False,current_content_authenticated=False,size_matches_historical=True),
        source_compatibility=source,
        state_definition=dict(reference='R: complete E9 state, all192 coordinates',
            native_control='N: complete native E140 state, independent original rolling history',
            composite='A: candidate arm coordinates plus matched-stage R protected coordinates',
            arm_coordinates=arms,protected_coordinates=[j for j in range(192) if j not in arms],
            nominal_model_instances='3 independent inference-owned models initially: E9 reference, E140 native, E140 composite; no shared mutable runtime state'),
        field_definition=dict(reference='dR = v9(R,t,C,H_R)',native='dN = v140(N,t,C,H_N)',
            composite_arm='dA_M = M v140(M A + P R,t,C,H_A)',
            composite_protected='A_P(stage)=R_P(stage); dA_P(stage)=dR_P(stage)',
            residual_identity='v9_M(x) + (v140_M(x)-v9_M(x)) = v140_M(x); no extra v9 evaluation at composite x',
            gain=1,learned_adapter=False,extra_learned_parameters=0),
        temporal_contract=dict(solver='original descending-time RK4/50, four windows, original full-frame prefix bridge',
            same_noise_schedule_for_three_tracks=True,noise_schedule='existing initial and prefix draws; local RNG, no antithetic or new seed selection',
            reference_history='only own R committed frames10:30',native_history='only own N committed frames10:30',
            composite_history='only own A committed frames10:30, protected coordinates already equal R',
            cold_first=True,known_prefix_later=20,lookahead=4,known_prefix_mask='whole frames, original bridge, never region-partial masks',
            RK4_stage='R k2 and k3 distinct; exact corresponding stage reference, not time-only lookup',
            first_commit='0:30',later_commit='20:30',future_or_GT_used_in_generation=False),
        differences_from_old=dict(E140='different feedback/state ownership; not its stopped native output relabeled',
            E142_E143='continuous cold-start own-history rollout; no borrowed fixed saved history',
            E145_E146='protected region imposed at every stage and next-window history; no endpoint splice',
            recent_heads='reuse fixed already-trained full arm readout, not learning or amplifying another weak head',
            existing_dual_executor='old requires equal parents plus trainable head; keep its guard unchanged, separate frozen composition component required'),
        null_and_failure_logic=dict(E9_as_all_fields='must reduce to native E9 under same arithmetic; future real invariance, not tested here',
            learned_gain_retention='must compare native E140 and composite on same new fixed support; old11.66percent not assumed',
            reject_if=['protected state/history differs from independent reference','no joint arm benefit under unchanged original gates',
                       'pose, amplitude, speed, local cost or world-hand regression under original limits',
                       'resource/deadline/identity failure; stop without retry, scaling, new seed or added training'],
            protected_local_not_world_guarantee=True,reference_E9_not_naturalness_certificate=True),
        proposed_comparison=dict(identities=identities,tracks=['E9 native','E140 native','E9-protected/E140-arm composite'],
            logical_fields_per_case=2400,logical_fields_all16=38400,
            field_count_only_not_execution_budget_or_wallclock_estimate=True,
            generation_before_any_legal_label_read=True,
            score='same current complete physical producer, same original joint gates, all left/right/local/pose/amplitude/hand/face costs',
            no_new_total_score=True,no_best_checkpoint_or_case_selection=True,
            reused_development_not_independent_confirmation=True),
        unresolved_before_real_execution=['dedicated inference-only composition runtime not implemented',
            'fresh checkpoint content/model-state authentication and same inference options at actual load',
            'finite owned resource/wallclock budget and one execution scope not yet allocated',
            'same-device reference/native/composite quality not measured'],
        execution_enabled=False,execution_ready=False,training_authorized=False,
        runnable_entry=None,execution_scope=None,queued_actions=[],
        new_models=0,new_fields=0,new_AD=0,new_updates=0,new_labels=0,
        model_checkpoint_payload_reads=0,new_motion_or_parameter_candidates_exported=False,
        default_inference_changed=False,original_quality_STOP_unchanged=True,bindings=bindings)
    for b in bindings:require(file_binding(b['path'])==b,'Existing evidence remains unchanged')
    require(not any(n.split('.')[0] in ('torch','numpy','models','trainers') for n in sys.modules),'Metadata only')
    bounded_json(OUT/'design_v1.json',design)
    print(json.dumps(dict(status=design['status'],source_identities_matched=len(source),
        historical_arm_jerk_change_percent=evidence['arm_jerk_relative_change_percent'],new_fields=0,new_updates=0,
        execution_enabled=False,checkpoint_payload_read=False),indent=2))


if __name__=='__main__':main()
