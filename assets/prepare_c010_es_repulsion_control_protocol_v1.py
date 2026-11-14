"""Write a disabled, metadata-only matched ES-repulsion control specification.

This is not a launcher: no models, arrays, optimizer, process creation, training
or evaluation. It freezes a single contrast and its new whole-task call ledger.
"""
from pathlib import Path
import copy
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_es_repulsion_control_protocol_20261025'
OLD=ROOT/'logs/c010_arm_eight_update_screen_20261025/actual_run/runtime_protocol_v1.json'
PAIR=ROOT/'logs/c010_conditional_endpoint_real_pair_20261025'
DATA=ROOT/'logs/c010_arm_opened_bank_adapter_20261024/export_v3'
def read(p):return json.loads(Path(p).read_text('utf8'))
def binding(p):
    p=Path(p);raw=p.read_bytes()
    return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def check(b):assert binding(b['path'])==b,'Changed recorded source '+b['path']
def save(n,x):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)

def main():
    OUT.mkdir(exist_ok=False)
    old=read(OLD);spec=old['fixed_spec'];old_bindings={r['path']:r for r in old['input_bindings']}
    gen_path=DATA/'generation/manifest_v1.json';label_path=DATA/'scoring/manifest_v1.json'
    check(old_bindings[str(gen_path)]);check(old_bindings[str(label_path)])
    gen=read(gen_path);labels=read(label_path)
    assert gen['generation_has_GT_or_statistics'] is False
    byclip={x['clip']:x for x in gen['chains']}
    data=copy.deepcopy(spec['data'])
    for role in ('train','development'):
        for row in data[role]:
            m=byclip[row['clip']]
            assert m['window_indices']==row['window_indices'] and m['source_speaker_id']==row['source_speaker_id']
            row['generation_binding_copied_from_manifest']=dict(path=str(DATA/'generation'/m['features']['path']),bytes=m['features']['bytes'],sha256=m['features']['sha256'])
            row['label_bindings_copied_from_manifest']=[dict(path=str(DATA/'scoring'/x['path']),bytes=x['bytes'],sha256=x['sha256'],identity=x['identity']) for x in labels['cases'] if x['identity']['clip']==row['clip']]
            assert row['label_bindings_copied_from_manifest']
    assert len(data['train'])==4 and len(data['development'])==8
    data['current_raw_arrays_read']=False;data['current_label_payloads_read']=False
    data['current_bank_payload_bytes_reverified']=False
    train_schedule=[dict(update=i+1,source_index=i%4,clip=data['train'][i%4]['clip'],pair_seed=251101+i,
                         replayed_from_previous_visit=False) for i in range(8)]
    monitor=[dict(source_index=i,clip=row['clip'],pair_seed=251201+i) for i,row in enumerate(data['train'])]
    common=dict(parent=copy.deepcopy(spec['parent']),residual=copy.deepcopy(spec['residual']),
        optimizer=copy.deepcopy(spec['optimizer']),train_schedule=train_schedule,
        train_monitor=dict(steps=[0,4,8],fixed_conditions=monitor,objective_readouts=['attraction','repulsion','full_ES'],
            zero_step='One common zero-head bank for both recipes; created before any update. Only valid for identical initial head/parent/options/conditions; otherwise stop, not silently rerun.',
            quality_selection_from_step4=False),
        sampling=dict(windows=4,poses_per_window=34,committed_frames=60,commit_sizes=[30,10,10,10],
            history_frames=20,RK4_steps_per_window=50,draws_per_update=2,
            pair_constructor='utils.c010_conditional_endpoint_pair.generate_conditional_endpoint_pair',
            noise='Existing local generator pair_seed produces16 distinct Gaussian tensors; shared within reference/candidate only, independent stream positions across draws; same schedules across recipes.',
            no_antithetic_or_paired_output_selection=True,own_history_for_each_draw_and_branch=True,
            two_full_generations_before_labels=True,new_noise_pair_each_update=True),
        distance='d(X,Y)=norm_F(ordered physical8-arm-joint rotation matrices(X)-matrices(Y))/sqrt(2*60*8); exact unsquared Euclidean norm, AA std floor0.01',
        CFM_loss_in_updates=False,old_four_physical_rollout_losses_in_updates=False,
        full_parent_model_and_buffers_frozen_eval=True,only34392_residual_parameters_trainable=True,
        initialization_local_seed=241024,old_failed_head_not_restored=True,
        independent_new_Adam_per_recipe=True,no_loss_or_gradient_norm_matching=True,
        monitor_and_eval_do_not_update=True,updates_per_recipe=8,head_snapshot_steps=[0,4,8])
    recipes=[dict(id='A_attraction',common_spec='common',objective='0.5*(d(X1,Y)+d(X2,Y))',gradient_term='terms.attraction'),
             dict(id='B_full_ES',common_spec='common',objective='0.5*(d(X1,Y)+d(X2,Y))-0.5*d(X1,X2)',gradient_term='terms.score')]
    entries=[dict(phase='shared_initial_train_monitor',recipes=['A_attraction','B_full_ES'],units=4,fields_per_unit=3200,total_fields=12800)]
    for recipe in recipes:
        for phase,units,cost in [('updates',8,4800),('fixed_train_monitor_4_and_8',8,3200),('development_endpoint_cases',16,1600)]:
            entries.append(dict(phase=phase,recipes=[recipe['id']],units=units,fields_per_unit=cost,total_fields=units*cost))
    total=sum(x['total_fields'] for x in entries);assert total==192000
    perrecipe={r['id']:sum(x['total_fields'] for x in entries if x['recipes']==[r['id']]) for r in recipes}
    assert set(perrecipe.values())=={89600}
    reused=read(PAIR/'owner_receipt_v1.json');assert reused['actual_field_calls']==4800 and reused['optimizer_updates']==0 and reused['resources_closed']
    gate=copy.deepcopy(spec['gates']);gate.pop('scorer_implemented_for_this_spec',None)
    sources=[Path(__file__),OLD,gen_path,label_path,
        ROOT/'paper-workbench/records/2026-10-25-c010-distribution-admission-scope-correction.md',
        ROOT/'logs/c010_distribution_admission_scope_20261025/final_handoff_v1.json',
        ROOT/'paper-workbench/records/2026-10-25-c010-conditional-distributional-objective.md',
        PAIR/'frozen_protocol_v1.json',PAIR/'owner_receipt_v1.json',PAIR/'completion_audit_v1.json',
        ROOT/'utils/c010_conditional_energy_score.py',ROOT/'utils/c010_conditional_endpoint_pair.py',
        ROOT/'utils/c010_arm_dual_executor.py',ROOT/'utils/c010_arm_screen_metrics.py',ROOT/'utils/c010_arm_screen_gate.py']
    plan=dict(schema='c010_es_repulsion_single_factor_control_spec_v1',status='SPECIFICATION_FROZEN_IMPLEMENTATION_PENDING_EXECUTION_DISABLED',
        execution_enabled=False,execution_ready=False,training_authorized_by_this_spec=False,executable_entrypoint=None,
        hypothesis='Under this finite budget, does the distribution separation term add rollout joint-quality benefit beyond the same two-draw attraction target?',
        single_factor='Include versus omit exactly0.5*d(X1,X2); all distance, samples, data, optimizer and deployment settings identical',
        not_a_direct_original_CFM_vs_new_training_objective_comparison=True,
        not_a_convergence_or_unique_FM_root_cause_test=True,
        why_this_candidate='Reuse original full-trajectory ES with an already executed real pair and no bandwidth/feature/weight selection; previous local counterexamples remain risks, not a universal statistical rejection rule.',
        common=common,recipes=recipes,data=data,
        run_order=['shared initial monitor','A updates1..4','A fixed monitor4','A updates5..8','A fixed monitor8',
                   'reset to identical initial head and fresh Adam','B updates1..4','B fixed monitor4','B updates5..8','B fixed monitor8',
                   'both fixed step8 endpoint development outputs','separate CPU scoring and complete paired report'],
        evaluation=dict(sources=8,seeds_per_source=[1234,4321],cases_per_recipe=16,total_candidate_cases=32,
            parent_reference='Fresh own E9 reference for every candidate draw. No cross-recipe reference-stage cache.',
            baseline_pairing='Same source/noise E9 reference per recipe; verify reference identity, do not use old scores as fresh measurements',
            compare_steps=[8],step4_not_selectable=True,independent_confirmation_sources=[],
            existing_numeric_gate_criteria=gate,legacy_gate_protocol_not_impersonated=True,
            old_gate_and_scorer_source_unchanged=True,
            paired_effect_readout='Report all A-B/E9 differences; pool RMS in energy, equal seeds inside source then equal8 sources. No p-values or independent-training-run claims.',
            incremental_support_rule='B passes inherited gate versus E9; B has no per-case fidelity/activity/range/seam/world cost increase versus A; all five core aggregates no worse, at least one improves>=5%. This is a new prospective finite-effect classification, not a changed old gate.',
            core_aggregates=['left_arm interior own jerk RMS','right_arm interior own jerk RMS','left_arm full amplitude absolute GT error','right_arm full amplitude absolute GT error','combined arm pose RMS'],
            incomplete='Any missing8-step arm, case or required field: incomplete, no result selection or promotion',
            outcome_interpretation=['finite incremental support, not generalization','B qualified but no clear incremental attribution','benefit with remaining regressions: no promotion','neither qualifies this budget: not proof all distribution training fails']),
        call_accounting=dict(entries=entries,total_actual_field_cap=total,unique_postbaseline_fields_per_recipe=perrecipe,
            shared_initial_fields=12800,attributed_fields_per_recipe_including_half_common=96000,
            one_training_pair='3200 forward+1600 candidate rematerialization=4800; derived from one real case, future trace must count actual calls',
            no_hidden_smoke_or_cost_probe=True,no_automatic_retry=True,no_automatic_followup=True,
            no_cross_recipe_training_or_reference_cache=True,
            shared_zero_reuse='Bookkeep same8 untrained draws for both recipe step0 reports; do not regenerate B step0 or treat reuse as new independent observations',
            if_actual_rematerialization_exceeds_budget='Stop incomplete at total cap; do not expand the budget'),
        limits=dict(owner_seconds=14400,worker_seconds=13800,watchdog_seconds=14100,
            shared_initial_monitor_seconds=1200,train_and_fixed_monitors_seconds_per_recipe=4200,
            development_seconds_per_recipe=1800,worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
            minimum_free_GPU_bytes=9<<30,minimum_available_host_bytes=12<<30,minimum_free_output_disk_bytes=8<<30,
            output_bytes=4<<30,log_bytes=64<<20,monotonic_total_deadline_never_reset=True),
        empirical_cost_evidence=dict(source=binding(PAIR/'owner_receipt_v1.json'),actual_case_fields=4800,actual_case_owner_seconds=reused['owner_seconds'],
            this_turn_no_runtime_resource_probe=True,new_plan_runtime_or_memory_guarantee=False,
            note='4hours is a proposed stop bound, not a completion estimate or old permit extension.'),
        required_future_implementation=['Objective selector in a new caller: attraction versus score before exactly one shared-head VJP; keep frozen old pair module/runner unchanged',
            'One owned whole-pair driver with two fresh Adam states, shared zero monitor bank and exact global/phase call accounting',
            'New paired evidence envelope reusing the numeric metric/gate definitions, not old protocol identity or old64000 training permit'],
        runtime_failure='Stop the whole owned task on nonfinite, integrity/isolation, deadline, resource or field-cap failure; close only owned tree; keep partial records and no automatic retry',
        quality_failure='Only score after all planned model runs. Preserve both arms even if one later fails quality; no midrun quality-based selection.',
        authorization='Standing no-additional-training request remains active. This specification creates no launch, reservation, scheduler or request for permission.',
        model_calls_this_turn=0,optimizer_updates_this_turn=0,new_motion_this_turn=0,checkpoint_or_payload_content_reads_this_turn=0,
        current_science_inputs_preserved=True,queued_actions=[],source_bindings=[binding(p) for p in sources])
    for b in plan['source_bindings']:check(b)
    assert not any(n.split('.')[0] in ('numpy','scipy','torch','models','trainers','datasets') for n in sys.modules)
    save('paired_protocol_v1.json',plan)
    print(json.dumps(dict(status=plan['status'],total_proposed_field_calls=total,updates_per_recipe=8,
        candidate_development_outputs=32,execution_enabled=False,model_calls_this_turn=0),indent=2))

if __name__=='__main__':main()
