"""Post-stop CPU evidence review; grants no execution or quality authority."""
from pathlib import Path
import json, sys, time
ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e306_restored_finite_v1 as p

def main():
    p.common.framework_free()
    start = time.monotonic()
    protocol = p.load('protocol_v1.json')
    outcome = p.load('actual_outcome_v1.json')
    baseline = p.load('progress_1.json')
    stderr = (p.OUT / 'stderr.txt').read_text(encoding='utf8')
    cleanup = outcome['owned_cleanup']
    p.require(outcome['result'] is None and outcome['optimizer_updates'] == 0, 'Failed point is not quality evidence')
    p.require('RuntimeError: Worker deadline' in stderr, 'Original worker deadline evidence')
    p.require(cleanup['job_empty'] and cleanup['job_close']['closed'] and cleanup['popen_close']['physical_handle_closed'] and not cleanup['failure_facts'], 'Original owned GPU process and handles closed')
    p.require(baseline['point'] == 'baseline_B1' and baseline['original_source_restored'] and all(v == 800 for v in baseline['counts'].values()), 'Only completed baseline point')
    for name in ('worker_result_v1.json', 'finite_point_outputs_v1.npz', 'author_review_v1.json', 'progress_2.json'):
        p.require(not (p.OUT / name).exists(), 'No complete corrected point or quality receipt')
    for row in protocol['sources'] + protocol['protected']:
        p.verify(row)
    proposal_path = 'logs/e305_restoration_proposal_20261015/proposal_review_v1.json'
    proposal = json.loads((ROOT / proposal_path).read_bytes())
    p.require(p.snapshot(proposal['proposal_binding']['path'])['binding'] == proposal['proposal_binding'], 'Existing corrected displacement unchanged')
    result = dict(status='FIXED_POINT_RESOURCE_STOP_QUALITY_UNAVAILABLE', original_outcome_binding=p.snapshot(p.NS + '/actual_outcome_v1.json')['binding'],
        protocol_binding=p.snapshot(p.NS + '/protocol_v1.json')['binding'], authorization_binding=p.snapshot(p.NS + '/user_authorization_v1.json')['binding'],
        baseline_binding=p.snapshot(p.NS + '/progress_1.json')['binding'], stderr_binding=p.snapshot(p.NS + '/stderr.txt')['binding'],
        proposal_review_binding=p.snapshot(proposal_path)['binding'], corrected_displacement_binding=proposal['proposal_binding'],
        completed_baseline_field_calls=800, actual_total_field_calls=None, actual_total_field_calls_lower_bound=800,
        completed_corrected_points=0, baseline_actual_seconds=baseline['seconds'], parent_actual_seconds=outcome['outer_elapsed_seconds'],
        worker_cap_seconds=protocol['worker_seconds'], whole_case_cap_seconds=protocol['owner_seconds'],
        original_owned_gpu_process_stopped=True, original_owned_handles_closed=True, cleanup_failure_facts=[],
        all_bound_sources_and_protected_files_unchanged=True, corrected_point_final_state_restore_confirmed=False,
        six_map_collection_completed=True, corrected_point_quality='NOT_EVALUATED', activity_regions_evaluated=0, quality_metrics_evaluated=0,
        optimizer_updates=0, training_admitted=False, post_stop_cpu_review_seconds=time.monotonic()-start,
        cpu_quality_attempt=dict(exit_code=1, reason='worker_result_v1.json absent; no metrics produced'),
        future_execution_authorized=False, new_gpu_calls=0)
    print(json.dumps(dict(status=result['status'], binding=p.save('resource_stop_review_v1.json', result))))

if __name__ == '__main__':
    main()
