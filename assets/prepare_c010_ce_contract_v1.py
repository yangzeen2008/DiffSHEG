"""Freeze C/E evaluation and explicit stop caps; no model/resource probing."""
from pathlib import Path
import copy
import json
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_ce_contract import SCHEMA,TERMS,protocol_sha
from utils.c010_original_endpoint_driver import C,E,RECIPES,tasks
from utils.c010_es_owned_process import file_binding,bounded_json


def build_plan():
    base=json.loads((ROOT/'logs/c010_original_endpoint_data_driver_20261025/original_endpoint_preparation_v1.json').read_text('utf8'))
    es=json.loads((ROOT/'logs/c010_es_repulsion_control_protocol_20261025/paired_protocol_v1.json').read_text('utf8'))
    p={k:copy.deepcopy(base[k]) for k in ('optimizer','parent','residual','data')}
    phases={'shared':1200,C+'/training':3000,E+'/training':4200,C+'/development':1800,E+'/development':1800}
    p.update(schema=SCHEMA,status='FROZEN_C_E_EVALUATION_AND_LIMITS_EXECUTION_DISABLED',recipes=list(RECIPES),
        execution_enabled=False,execution_ready=False,training_authorized=False,executable_entrypoint=None,
        owner_scorer_sealed_assembly_complete=False,real_capture_adapter_executed=False,
        field_cap=153824,updates_per_recipe=8,endpoint_step=8,head_snapshot_steps=[0,4,8],
        original_terms=list(TERMS),estimand='equal8 updates / fixed source-window draw slots; NOT equal compute or equal supervised-frame count',
        equal_compute_claimed=False,old_A_B_permit_or_identity_reused=False,
        limits=dict(owner_seconds=14400,worker_seconds=13800,watchdog_seconds=14100,phase_seconds=phases,
            CPU_scoring_seconds=600,worker_RSS_bytes=8<<30,GPU_allocated_bytes=6<<30,GPU_reserved_bytes=8<<30,
            minimum_free_GPU_bytes=9<<30,minimum_available_host_bytes=12<<30,minimum_free_output_disk_bytes=8<<30,
            output_bytes=4<<30,log_bytes=64<<20),
        limits_are_stop_bounds_not_completion_or_resource_guarantees=True,
        control_monitor=dict(role='fixed32_training_window_draw_slots_only_not_E095_grid_or_convergence',
            primary_endpoint=8,per_source_absolute_resolution=1e-5,per_source_relative_resolution=1e-4,
            manipulation='every4 source total drops strictly more than abs_resolution + relative_resolution*zero_step_total',
            diagnostic_step4_only=True,no_development_semantic_recovery_added=True),
        quality=dict(numeric_metric_and_gate_definitions='unchanged original per-case nonregression and5 core benefits versus own E9',
            sources=8,seeds=[1234,4321],per_recipe_cases=16,unique_committed_frames=60,
            cross_recipe_comparison='all existing cost fields no worse and five core quantities no worse, at least one>=5% lower',
            no_threshold_relaxation=True,independent_confirmation=False,naturalness='NOT_MEASURED',
            no_unique_root_cause_or_convergence_claim=True,no_default_promotion=True),
        original_candidate_binding=file_binding(ROOT/'logs/c010_original_control_graph_20261025/comparison_candidate_v1.json'),
        input_join_binding=file_binding(ROOT/'logs/c010_original_endpoint_data_driver_20261025/input_join_v1.json'),
        source_namespace_policy='new C/E capture, runtime, metric and terminal schemas; only leaf metric math and generic Job ownership reused',
        label_boundary='C reads supervised labels for original bridge; ES generation args are condition-only and its loss label callback follows both returns; no whole-worker GT-free claim',
        no_retry_or_auto_extension=True,model_calls_this_preparation=0,optimizer_updates_this_preparation=0,queued_actions=[])
    assert sum(phases.values())+p['limits']['CPU_scoring_seconds']==12600<13800<14100<14400
    # Metadata/config lineage for the existing fixed E9 loader, not an old permit.
    runtime_binding=next(b for b in es['source_bindings'] if b['path'].endswith('actual_run\\runtime_protocol_v1.json')
                         or b['path'].endswith('actual_run/runtime_protocol_v1.json'))
    paths=['utils/c010_ce_contract.py','utils/c010_ce_evaluation.py','utils/c010_ce_capture.py',
           'assets/c010_ce_owned_runtime_v1.py','assets/prepare_c010_ce_contract_v1.py',
           'utils/c010_original_endpoint_driver.py','utils/c010_original_source_adapter.py',
           'utils/c010_original_objective_control.py','utils/c010_conditional_endpoint_pair.py',
           'utils/c010_conditional_energy_score.py','utils/c010_es_control_objective.py',
           'utils/c010_arm_screen_metrics.py','utils/c010_arm_screen_gate.py','utils/c010_es_control_evaluation.py',
           'utils/c010_es_owned_process.py','utils/c010_es_bound_inputs.py']
    p['source_bindings']=[file_binding(ROOT/x) for x in paths]+[runtime_binding]
    p['data']['motion_cache_id']=es['data']['motion_cache_id']
    p['schedule']=[dict(index=t.index,phase=t.phase,recipe=t.recipe,kind=t.kind,step=t.step,
                        source_index=t.source_index,seeds=list(t.seeds),field_cap=t.field_cap) for t in tasks(p)]
    assert sum(t['field_cap'] for t in p['schedule'])==153824
    return p


def main():
    p=build_plan()
    out=ROOT/'logs/c010_ce_contract_20261025';out.mkdir(exist_ok=False)
    bounded_json(out/'ce_protocol_v1.json',p)
    print(json.dumps(dict(status=p['status'],protocol_sha256=protocol_sha(p),field_cap=153824,
                         owner_stop_seconds=14400,execution_enabled=False)))


if __name__=='__main__':main()
