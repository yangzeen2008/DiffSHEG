"""Prepare a disabled C-only32-step calibration DESIGN, never a training runner.

Select one update-count candidate using only the completed C training monitor's
resolution/drop ratios. Keep lr, parent, head, objective, draw prefix and gates.
No tensor/label/parent reads, model imports, optimizer, sampling or GPU probing.
"""
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_original_endpoint_driver import C,tasks,original_seeds,require
from utils.c010_es_owned_process import bounded_json,file_binding

ATTEMPT=ROOT/'logs/c010_ce2_fixed_single_attempt_20261024T212119Z'
OUT=ROOT/'logs/c010_c32_calibration_design_20261025'


def read(path):
    path=Path(path);require(path.stat().st_size<=8<<20,'Bounded existing metadata')
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    run=ATTEMPT/'actual_run';old=read(ATTEMPT/'enabled_protocol_v1.json')
    decision=read(run/'production_decision_v1.json');worker=read(run/'production_worker_v1.json')
    captures=read(run/'production_captures_v1.json')
    inputs=[file_binding(p) for p in (ATTEMPT/'enabled_protocol_v1.json',run/'production_decision_v1.json',
        run/'production_worker_v1.json',run/'production_captures_v1.json',
        ROOT/'logs/c010_ce2_intervention_strength_20261025/final_handoff_v1.json',
        ROOT/'paper-workbench/records/2026-09-25-v5-memorization-lr-pair.md',
        ROOT/'paper-workbench/records/2026-10-25-c010-arm-eight-update-screen-result.md')]
    checks=decision['control_monitor']['checks']
    require(len(checks)==4 and all(c['drop']>0 for c in checks),'Positive measured C drops on four sources')
    ratios=[dict(source_index=c['source_index'],drop=c['drop'],resolution=c['resolution'],
                 resolution_over_observed_drop=c['resolution']/c['drop']) for c in checks]
    largest=max(x['resolution_over_observed_drop'] for x in ratios)
    factor=1
    while factor<=largest:factor*=2
    require(factor==4,'Only the single stated4x-count candidate; no automatic different design')
    steps=old['updates_per_recipe']*factor;require(steps==32,'Single32-step design')
    rows=[]
    def add(kind,step,source=-1,seeds=(),fields=0):
        rows.append(dict(index=len(rows),kind=kind,step=step,source_index=source,seeds=list(seeds),field_cap=fields))
    def monitors(step):
        for source in range(4):add('original_monitor',step,source,original_seeds(261003000,source),8)
    add('initialize_fresh_C_and_empty_Adam',0);monitors(0)
    for step in range(1,steps+1):
        add('original_update',step,(step-1)%4,original_seeds(261001000,step),8)
        add('save_head_and_Adam_no_fields',step)
        if step in (8,16,32):monitors(step)
    updates=[x for x in rows if x['kind']=='original_update']
    monitors_list=[x for x in rows if x['kind']=='original_monitor']
    previous=[asdict(t) for t in tasks(old) if t.recipe==C and t.kind=='original_update']
    for a,b in zip(updates[:8],previous):
        require((a['step'],a['source_index'],a['seeds'],a['field_cap'])==
                (b['step'],b['source_index'],list(b['seeds']),b['field_cap']),'Exact existing first8 draw prefix')
    seen_monitor={(m['source_index'],seed) for m in monitors_list for seed in m['seeds']}
    require(not any((u['source_index'],seed) in seen_monitor for u in updates for seed in u['seeds']),
            'No exact source+draw training/monitor collision in this32-step plan')
    fields=sum(x['field_cap'] for x in rows)
    require(fields==384 and len(updates)==32 and len(monitors_list)==16,'256 update+128 monitor fields')
    original_monitor=copy.deepcopy(old['control_monitor'])
    original_monitor.update(primary_endpoint=32,diagnostic_steps=[8,16],
        diagnostic_step4_only=False,role='same_original_four_source_fixed32_draw_slots_control_operation_only')
    head8_hashes={m['residual_sha256'] for m in captures['cases'] if m['recipe']==C}
    require(len(head8_hashes)==1,'One archived C step8 head content hash')
    raw=dict(heads_0_through32=33*34392*4,Adam_first_and_second_moments_32=32*2*34392*4,
        monitor_hidden_0_and32=64*34*512*4,monitor_instant_residual_0_and32=64*34*24*4)
    source_files=('utils/c010_original_objective_control.py','utils/c010_original_source_adapter.py',
        'utils/c010_arm_dual_executor.py','utils/c010_es_bound_inputs.py','utils/c010_es_owned_process.py',
        'utils/c010_ce_live_outputs.py')
    OUT.mkdir(exist_ok=False)
    protocol=dict(schema='c010_C32_intervention_calibration_design_v1',status='DESIGN_ONLY_NO_TRAINING_RUNTIME_OR_ADMISSION',
        execution_enabled=False,execution_ready=False,training_authorized=False,executable_entrypoint=None,
        scope='C-only fresh32-step update-count calibration; no E run or development sampling',
        parent=copy.deepcopy(old['parent']),residual=copy.deepcopy(old['residual']),optimizer=copy.deepcopy(old['optimizer']),
        original_terms=copy.deepcopy(old['original_terms']),training_sources=copy.deepcopy(old['data']['train']),
        original_candidate_binding=old['original_candidate_binding'],input_join_binding=old['input_join_binding'],
        one_changed_training_factor='fixed update count8 to32',fresh_initialization=True,restore_prior_step8_or_Adam=False,
        source_order='0,1,2,3 repeated eight times',updates=32,head_VJPs=32,field_cap=fields,
        update_fields=256,monitor_fields=128,monitor_steps=[0,8,16,32],tasks=rows,
        optimizer_snapshot_steps=list(range(33)),control_monitor=original_monitor,
        prefix_replay=dict(before_step9_required=True,initial_head_content_sha256=worker['initializations'][C]['head_sha256'],
            step8_head_content_sha256=next(iter(head8_hashes)),comparison='exact content tree hash, not torch file byte hash',
            failure='STOP_NO_FURTHER_UPDATE_NO_TOLERANCE_FALLBACK'),
        decision=dict(endpoint=32,requires_all_four_original_loss_drops_strictly_exceed_existing_resolution=True,
            pass_status='CONTROL_OPTIMIZATION_CALIBRATED_NOT_QUALITY_OR_TARGET_ADMISSION',
            fail_status='CONTROL_CALIBRATION_INCONCLUSIVE_STOP',no_intermediate_best_selection=True,
            no_automatic_64_step_extension=True,quality_scores_not_computed=True,
            physical_quality_gates_unchanged=True,default_promotion=False),
        observability=dict(head_and_Adam_after_each_update=True,empty_initial_Adam=True,
            instantaneous_head_input512_and_output24_on_monitor_steps=[0,32],
            observer_does_not_add_model_calls=True,
            observed_domain='original supervised GT/noisyGT bridge only, not deployment own-history states',
            deployment_response_curve_or_capacity_not_proven=True),
        limits=dict(owner_seconds=600,worker_seconds=540,watchdog_seconds=570,CPU_readback_seconds=60,
            worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
            minimum_free_GPU_bytes=9<<30,minimum_available_host_bytes=12<<30,
            minimum_free_output_disk_bytes=1<<30,output_bytes=64<<20,log_bytes=8<<20),
        raw_tensor_storage_estimate_bytes=raw,storage_estimate_excludes_containers_and_logs=True,
        calibration_choice=dict(selection_inputs='only archived C fixed training control checks; no development score selection',
            ratios=ratios,strict_linear_proxy_needed_factor=largest,selected_update_count_factor=factor,
            rule='smallest power of two strictly greater than max resolution/drop, fixed one candidate',
            is_heuristic_not_a_prediction_or_guarantee=True,linear_step_scaling_not_established=True),
        prior_attempt_bindings=inputs,source_bindings=[file_binding(ROOT/f) for f in source_files],
        builder_binding=file_binding(__file__),prior_CE2_protocol_mutated=False,authorization_created=False,
        automatic_retry=False,automatic_extension=False,queued_actions=[])
    bounded_json(OUT/'disabled_design_v1.json',protocol)
    for b in inputs+protocol['source_bindings']:require(file_binding(b['path'])==b,'Old input/source changed')
    require(sum(raw.values())<32<<20,'Raw tensor storage estimate must fit with output margin')
    require(all(protocol[k] is False for k in ('execution_enabled','execution_ready','training_authorized')),'Design stays disabled')
    require(not any(n.split('.')[0] in ('torch','models','trainers') for n in sys.modules),'No tensor/model import')
    bounded_json(OUT/'design_arithmetic_readback_v1.json',dict(status='DISABLED_DESIGN_METADATA_AND_ARITHMETIC_PASS_NOT_RUNTIME_OR_QUALITY',
        update_tasks=32,monitor_tasks=16,updates_and_VJPs_planned_not_executed=32,model_calls_planned_not_executed=384,
        update_fields=256,monitor_fields=128,source_counts={str(s):sum(u['source_index']==s for u in updates) for s in range(4)},
        first8_draws_match=True,no_exact_source_draw_monitor_collision=True,
        largest_resolution_to_drop_ratio=largest,heuristic_count_factor=4,proposed_learning_rate=old['optimizer']['learning_rate'],
        raw_tensor_estimate_bytes=sum(raw.values()),new_model_calls=0,new_AD=0,new_updates=0,new_optimizer_instances=0,
        new_sampling=0,parent_or_label_payload_reads=0,GPU_probe=False,public_training_launcher_created=False,
        requires_future_implementation_and_bounded_start=True,queued_actions=[],design_binding=file_binding(OUT/'disabled_design_v1.json')))
    print(json.dumps(dict(status=protocol['status'],proposed_steps=32,proposed_learning_rate=old['optimizer']['learning_rate'],
        proposed_model_calls=384,largest_resolution_to_drop_ratio=largest,new_model_calls=0,new_updates=0),ensure_ascii=False))


if __name__=='__main__':main()
