# -*- coding: utf-8 -*-
"""Bounded CPU attribution of already saved real outputs; no new parameter point."""
from pathlib import Path
from decimal import Decimal, localcontext
import ast
import collections
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c

SOURCE = 'assets/analyze_e377_saved_point_failures_v1.py'
NS = 'logs/e377_saved_point_attribution_20261018'
OUT = ROOT / NS


def read(path):
    return json.loads((ROOT / path).read_bytes())


def load(name):
    return read(NS + '/' + name)


def save(name, value):
    raw = (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf8')
    c.require(len(raw) < 4 << 20, 'Bounded small attribution metadata')
    with (OUT / name).open('xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())
    return c.snapshot(NS + '/' + name)['binding']


def prepare():
    c.framework_free(); c.require(not OUT.exists(), 'Unique saved-output attribution')
    previous = 'logs/e376_saved_anchor_fixed_point_20261018/'
    protocol = read(previous + 'protocol_v1.json')
    delivered = read(previous + 'actual_execution_delivery_v1.json')
    c.require(delivered['status'] == 'PASS_E376_ACTUAL_RESULT_DELIVERED' and delivered['original_resources_closed'],
              'Actual case fully reviewed and original resources closed')
    materials = {r['role']: r for r in protocol['materials']}
    inputs = dict(protocol=previous + 'protocol_v1.json', gate=previous + 'native_metrics_and_full_gate_review_v1.json',
        summary=previous + 'actual_execution_result_20261018_v1.json', requirements=previous + 'next_saved_output_CPU_requirements_v1.json',
        candidate=previous + 'finite_point_outputs_v1.npz', anchor=materials['anchor_raw']['binding']['path'],
        bank=materials['bank']['binding']['path'], full_floors=materials['full_floors']['binding']['path'],
        problem=materials['fixed_problem']['binding']['path'], export=materials['candidate_review']['binding']['path'],
        solution='logs/e373_current28_cpu_assessment_20261018/small_coordinate_minimum_displacement_solution_v1.json',
        coverage=materials['quality_coverage']['binding']['path'])
    require = read(inputs['requirements'])
    c.require(c.snapshot(inputs['candidate'])['binding'] == require['actual_output_binding']
        and c.snapshot(inputs['gate'])['binding'] == require['full_gate_review_binding'], 'Exact already saved case inputs')
    sources = [c.snapshot(p) for p in dict.fromkeys([SOURCE, 'assets/audit_e376_saved_anchor_fixed_point_v1.py',
        'assets/probe_e376_saved_anchor_fixed_point_v1.py', 'assets/experimental_rollout_pair_quality_v1.py',
        'assets/face_min_branch_e338_v1.py'] + list(c.HELPERS))]
    sources += [r for r in protocol['sources'] if r['binding']['path'] in
        ('utils/rollout_objectives.py', 'utils/deployment_contract.py', 'datasets/rotation_converter.py', 'datasets/beat_bvh_layout.py')]
    for row in sources + protocol['protected']: c.verify(row)
    OUT.mkdir()
    b = save('CPU_attribution_plan_v1.json', dict(status='FROZEN_CPU_SAVED_REAL_OUTPUT_ATTRIBUTION_NO_NEW_MODEL',
        inputs={k: c.snapshot(v) for k, v in inputs.items()}, sources=sources, protected=protocol['protected'],
        worker_seconds=60, parent_seconds=80, CPU_RSS_bytes=2 << 30, output_bytes=16 << 20,
        direct_human_reply='好按方案进行', scope='Saved outputs only: independent physical/stencil localisation, exact28 prediction comparison and all147 guard changes. No GPU, solve, coefficient change or new point.',
        automatic_retries=0, new_GPU_calls=0, new_parameter_VJPs=0, new_solves=0, new_updates=0, training_authorized=False))
    print(json.dumps(dict(status='PASS_E377_CPU_PREPARED', binding=b)), flush=True)


def worker():
    c.framework_free(); began = time.monotonic(); plan, consumed = load('CPU_attribution_plan_v1.json'), load('CPU_consumed_v1.json')
    c.require(os.getppid() == consumed['parent_pid'] and os.environ.get('E377_NONCE') == consumed['nonce'], 'Original owned CPU child')
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(ROOT / '.venv/Lib/site-packages'))
    import numpy as np
    import torch
    import psutil
    torch.set_num_threads(1); process = psutil.Process(); peak = 0
    def budget():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        c.require(time.monotonic() - began < 60 and peak < 2 << 30 and not (OUT / 'STOP.json').exists(), 'CPU60sec/2GiB/STOP')
        c.require(not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models', 'trainers') for n in sys.modules), 'No model/trainer or CUDA')
        c.require(sum(f.stat().st_size for f in OUT.iterdir() if f.is_file()) < 16 << 20, 'CPU attribution output16MiB')
    for row in plan['sources'] + plan['protected'] + list(plan['inputs'].values()): c.verify(row, budget)
    get = lambda key: read(plan['inputs'][key]['binding']['path'])
    gate, summary, protocol, problem, solution, export = (get(k) for k in ('gate', 'summary', 'protocol', 'problem', 'solution', 'export'))
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    physical_leaves(protocol, budget)
    from utils.rollout_objectives import (_physical, _temporal, _groups, _rotation_log, rollout_support,
        compute_rollout_objectives, CANONICAL_SPINE_NECK_141_JOINTS)
    from utils.deployment_contract import FACIAL_CHANNELS
    from assets.experimental_rollout_pair_quality_v1 import profile
    from assets.face_min_branch_e338_v1 import inspect
    def archive(key):
        with np.load(ROOT / plan['inputs'][key]['binding']['path'], allow_pickle=False) as z: return {k: z[k].copy() for k in z.files}
    bank = archive('bank'); saved, anchor_saved = archive('candidate'), archive('anchor')
    points = dict(anchor_E346=anchor_saved['fixed_candidate_committed'], fixed_candidate=saved['fixed_candidate_committed'])
    c.require(len(saved) == 13 and all(np.isfinite(v).all() for v in saved.values())
        and all(v.shape == (1, 60, 192) and v.dtype == np.float64 for v in points.values()), 'Actual committed finite Double arrays')
    truth = torch.from_numpy(bank['gt_normalized'][0, :60][None].astype(np.float64))
    stats = dict(mean_axis_angle=bank['aa_mean'], std_axis_angle=bank['aa_std'], face_mean=bank['face_mean'], face_std=bank['face_std'])
    physical, temporal, replay_metrics = {}, {}, {}
    with torch.no_grad():
        physical['GT'] = _physical(truth, **stats)
        temporal['GT'] = _temporal(*physical['GT'], 1/15)
        for label, raw in points.items():
            budget(); tensor = torch.from_numpy(raw)
            m = compute_rollout_objectives(tensor, truth, unit_kind='cold_start', dt=1/15, amplitude_block_frames=10, **stats)['metrics']
            c.require(m == gate['metrics'][label] and profile(m) == gate['profiles'][label], 'Exact original physical evaluator reproduces every saved native metric')
            replay_metrics[label] = m; physical[label] = _physical(tensor, **stats); temporal[label] = _temporal(*physical[label], 1/15)
    by_metric = {r['metric']: r for r in gate['all173_actual_changes_from_E346']}
    new = [r for r in by_metric.values() if r['new_failure']]
    failed_old = [r for r in by_metric.values() if not r['was_passing'] and not r['actual_passed']]
    repaired = [r for r in by_metric.values() if not r['was_passing'] and r['actual_passed']]
    measured_pass = [r for r in by_metric.values() if r['was_passing'] and r['derivative_available']]
    unmeasured_pass = [r for r in by_metric.values() if r['was_passing'] and not r['derivative_available']]
    c.require(len(new) == 21 and len(failed_old) == 6 and len(repaired) == 20 and len(measured_pass) == 2
        and len(unmeasured_pass) == 145 and all(not r['derivative_available'] for r in new), 'Exact repair/protection gap partition')
    family = lambda k: 'amplitude' if k.startswith('amplitude_') else ('adjacent_peak_alias' if k.startswith('max_adjacent') else ('physical_face_min' if k.startswith('face_range') else 'temporal_component'))
    families = {key: [r for r in new if family(r['metric']) == key] for key in ('amplitude', 'adjacent_peak_alias', 'physical_face_min', 'temporal_component')}
    c.require({k: len(v) for k,v in families.items()} == dict(amplitude=13, adjacent_peak_alias=4, physical_face_min=1, temporal_component=3), '21 raw metrics partitioned, not independent events')
    # Recompile the fixed local native predictions in Decimal60; no solve or refit.
    prediction_rows = []
    with localcontext() as ctx:
        ctx.prec = 60
        D = lambda x: Decimal(str(x))
        for i, row in enumerate(problem['rows']):
            budget(); cap = D(row['original_native_cap']); before = D(row['current_native_value'])
            expected = before + cap * sum((D(a)*D(z) for a,z in zip(problem['cap_relative_response_matrix'][i], solution['unit_direction_coefficients'])), D(0))
            measured = by_metric[row['metric']]; eff = export['effective_first_order_predictions'][i]['effective_first_order_native_prediction']
            c.require(row['metric'] == export['effective_first_order_predictions'][i]['metric']
                and abs(float((D(eff)-expected)/cap)) < 1e-12, 'Decimal fixed28 predictions agree with full saved-byte parameter-addition review')
            actual = D(measured['actual_candidate_value']); target = D(row['predicted_native_upper'])
            prediction_rows.append(dict(metric=row['metric'], role=row['role'], original_native_cap=float(cap), E346_value=float(before),
                Decimal60_linear_prediction=str(expected), effective_saved_byte_linear_prediction=eff, actual_native_value=float(actual),
                predicted_upper=float(target), predicted_native_excess=str(expected-target), actual_native_excess=float(actual-target),
                actual_minus_linear=float(actual-D(eff)), residual_over_original_cap=float((actual-D(eff))/cap),
                local_constraint_active=row['metric'] in solution['active_upper'], actual_improved=bool(actual<before),
                original_actual_gate_passed=measured['actual_passed'], no_new_prediction_fit=True))
    remaining_prediction = [r for r in prediction_rows if r['metric'] in {x['metric'] for x in failed_old}]
    c.require(len(remaining_prediction) == 6 and all(r['actual_improved'] and r['actual_minus_linear'] > 0 for r in remaining_prediction), 'All six improved but finite response falls short of fixed local prediction')
    save('fixed28_finite_response_attribution_v1.json', dict(status='PASS_SAVED_FIXED28_NATIVE_PREDICTION_ATTRIBUTION_NO_REFIT',
        rows=prediction_rows, remaining_six=remaining_prediction, all28_actual_improved=all(r['actual_improved'] for r in prediction_rows),
        boundary_target_has_no_certified_finite_margin=True,
        interpretation='These are observed finite-response residuals from one point, not proven pure Hessian curvature. Derivative approximation error, higher-order response and nonsmooth branch changes are not separately identifiable here. No safe radius, rescaling or new solve is inferred.'))
    gestures, faces = _groups(CANONICAL_SPINE_NECK_141_JOINTS)
    # Four failed peak scalars may be aliases of the same actual joint transition.
    peak_rows = []
    angles = {label: torch.linalg.vector_norm(temporal[label][0][0], dim=-1)[0].numpy() * (1/15) for label in physical}
    for row in families['adjacent_peak_alias']:
        unused, scope, group = row['metric'].split('/')
        support = rollout_support('cold_start', 1); selected = support['endpoints'][support['masks'][scope]].numpy()
        ids = gestures[group]; block = angles['fixed_candidate'][selected-1][:, ids]
        ti, ji = np.unravel_index(np.argmax(block), block.shape); endpoint, joint = int(selected[ti]), int(ids[ji])
        value = float(block[ti, ji]); c.require(math.isclose(value, row['actual_candidate_value'], rel_tol=1e-12, abs_tol=1e-15), 'Actual independent peak location matches native scalar')
        peak_rows.append(dict(metric=row['metric'], frame_from=endpoint-1, frame_to=endpoint, joint_index=joint,
            joint_name=CANONICAL_SPINE_NECK_141_JOINTS[joint], actual_radians=value, E346_same_transition_radians=float(angles['anchor_E346'][endpoint-1,joint]),
            GT_same_transition_radians=float(angles['GT'][endpoint-1,joint]), original_cap=row['original_cap']))
    events = {(r['frame_from'], r['frame_to'], r['joint_index']) for r in peak_rows}
    c.require(len(events) == 1, 'Four failed maxima are one shared physical transition, not four independent failures')
    # Exact temporal-component attribution using the evaluator's original stencils.
    stencil_rows = []
    for row in families['temporal_component']:
        budget(); unused, component, scope, group = row['metric'].split('/')
        face = component.startswith('face_'); order = 3 if component.endswith('jerk') else 2
        support = rollout_support('cold_start', order); endpoints = support['endpoints'][support['masks'][scope]].numpy()
        ids = faces[group] if face else gestures[group]; cells = {}
        for label in points:
            if face: diff = temporal[label][1][order] - temporal['GT'][1][order]; error = diff.square()[0]
            else: diff = temporal[label][0][order-1] - temporal['GT'][0][order-1]; error = diff.square().sum(-1)[0]
            cells[label] = error[endpoints-order][:, ids].numpy()
            c.require(math.isclose(float(cells[label].mean()), gate['profiles'][label][row['metric']], rel_tol=1e-12, abs_tol=1e-12), 'Original exact physical temporal stencil mean reproduced')
        delta = (cells['fixed_candidate']-cells['anchor_E346'])/cells['fixed_candidate'].size
        records = [dict(endpoint=int(t), stencil_frames=list(range(int(t)-order,int(t)+1)),
            delta_in_native_mean=float(delta[k].sum()), E346_component_contribution=float(cells['anchor_E346'][k].sum()/delta.size),
            actual_component_contribution=float(cells['fixed_candidate'][k].sum()/delta.size)) for k,t in enumerate(endpoints)]
        c.require(math.isclose(math.fsum(r['delta_in_native_mean'] for r in records), row['actual_change'], rel_tol=1e-10, abs_tol=1e-10), 'All stencil contributions sum to actual native change')
        names = FACIAL_CHANNELS if face else CANONICAL_SPINE_NECK_141_JOINTS
        columns = [dict(index=int(j), name=names[j], delta_in_native_mean=float(delta[:,k].sum())) for k,j in enumerate(ids)]
        stencil_rows.append(dict(metric=row['metric'], exact_stencil_count=len(records), rows=records,
            largest_positive_contributions=sorted(records,key=lambda r:r['delta_in_native_mean'],reverse=True),
            channel_or_joint_contributions=sorted(columns,key=lambda r:r['delta_in_native_mean'],reverse=True),
            exact_all_contributions_sum_to_actual_change=True))
    floor_spec = get('full_floors'); branches = {}
    for label, raw in points.items():
        branch, unused, cells = inspect(np, raw, bank, faces['other_face'], list(FACIAL_CHANNELS), floor_spec['original_error_cap'])
        branches[label] = dict(branch=branch, violating_cells=[r for r in cells if r['current_lower_violation']])
        c.require(branch['absolute_error'] == gate['profiles'][label]['face_range_absolute_error/other_face/min'], 'Exact raw face minimum and native error parity')
    c.require(branches['fixed_candidate']['branch'] == gate['physical_min_branch']
        and len(branches['anchor_E346']['violating_cells']) == 0 and len(branches['fixed_candidate']['violating_cells']) == 1,
        'One new physical lower-floor violation independently located from actual raw output')
    bad = dict(branches['fixed_candidate']['violating_cells'][0]); t, ch = bad['frame'], bad['channel_index']
    bad['E346_same_cell_value'] = float(physical['anchor_E346'][1][0,t,ch]); bad['GT_same_cell_value'] = float(physical['GT'][1][0,t,ch])
    bad['actual_change'] = bad['anchor_value']-bad['E346_same_cell_value']
    save('new_failure_physical_locations_v1.json', dict(status='PASS_REAL_SAVED_PHYSICAL_PEAK_STENCIL_AND_FLOOR_ATTRIBUTION',
        four_peak_aliases=peak_rows, distinct_peak_event_count=len(events), temporal_components=stencil_rows,
        minimum_branches=branches, unique_new_floor_cell=bad, frame_indexing='zero-based committed60 frames; intervals stop-exclusive',
        localisation_is_not_a_parameter_branch_causal_proof=True, output_radius_never_used_as_parameter_step_radius=True))
    amp_rows = []
    for row in families['amplitude']:
        unused, scope, span, kind, group = row['metric'].split('/'); start, stop = map(int,span.split(':'))
        values = {}
        for label,m in replay_metrics.items():
            section = m['full_unit_amplitude'] if scope=='full' else m['amplitude']
            pred = section['prediction'] if scope=='full' else section['prediction'][start//10]
            target = section['target'] if scope=='full' else section['target'][start//10]
            values[label] = dict(amplitude=pred[kind][group], target=target[kind][group], signed_error=pred[kind][group]-target[kind][group])
            c.require(abs(values[label]['signed_error']) == gate['profiles'][label][row['metric']], 'Native signed amplitude and absolute error exactly reproduced')
        amp_rows.append(dict(metric=row['metric'], group=group, span=[start,stop], canonical42_region=group not in ('all','face'),
            original_cap=row['original_cap'], E346=values['anchor_E346'], actual=values['fixed_candidate'],
            crossed_target=values['anchor_E346']['signed_error']*values['fixed_candidate']['signed_error']<0,
            actual_amplitude_change=values['fixed_candidate']['amplitude']-values['anchor_E346']['amplitude']))
    c.require(len(amp_rows)==13 and sum(r['canonical42_region'] for r in amp_rows)==11, '13 amplitude metrics include11 canonical regions and two aggregate diagnostics')
    save('new_amplitude_failures_v1.json', dict(status='PASS_SAVED_NATIVE_AMPLITUDE_SIDE_AND_INTERVAL_ATTRIBUTION', rows=amp_rows,
        new_canonical42_failures=11, repaired_canonical42_failures=1, previous_canonical_passed=41, actual_canonical_passed=31,
        overlapping_full_and_block_metrics_are_not_independent_samples=True))
    protection = dict(status='PASS_ALL173_ACTUAL_OUTCOME_AND_DERIVATIVE_COVERAGE_PARTITION',
        modeled_failed=dict(count=26,repaired=20,remaining_failed=6,all_improved=all(by_metric[r['metric']]['actual_change']<0 for r in problem['rows'] if r['role']=='failed_target_to_original_cap')),
        modeled_passing=dict(count=2,rows=measured_pass,both_improved=all(r['actual_change']<0 for r in measured_pass)),
        unmodeled_passing=dict(count=145,new_failures=21,worsened_but_still_passing=sum(r['worsened'] and r['actual_passed'] for r in unmeasured_pass),not_worsened=sum(not r['worsened'] for r in unmeasured_pass)),
        new_failure_family_counts={k:len(v) for k,v in families.items()},all_new_failures_unmodeled=True,
        current_failures=27,current_passed=146,all173_rows=list(by_metric.values()),
        no_infeasibility_or_generalization_claim=True)
    save('protection_gap_and_actual_outcomes_v1.json', protection)
    budget()
    # Standalone diagnostic plot; no manuscript or existing figure is changed.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    axes[0].barh(['Old failures (26)','Passing guards w/o derivatives (145)'],[20,0],label='Repaired',color='#2f855a')
    axes[0].barh(['Old failures (26)','Passing guards w/o derivatives (145)'],[6,21],left=[20,0],label='Failed after point',color='#c53030')
    axes[0].barh(['Old failures (26)','Passing guards w/o derivatives (145)'],[0,124],left=[26,21],label='Still passed',color='#718096')
    axes[0].set_title('Actual outcome counts');axes[0].set_xlabel('Metric predicates (not independent samples)');axes[0].legend(fontsize=8,loc='lower right')
    friendly={'component_mse/face_reconstruction/full/mouth_jaw':'Mouth reconstruction: full',
        'component_mse/face_reconstruction/interior/mouth_jaw':'Mouth reconstruction: interior',
        'component_mse/gesture_jerk/interior/left_fingers':'Left finger jerk: interior',
        'component_mse/gesture_pose/full/right_fingers':'Right finger pose: full',
        'component_mse/gesture_pose/interior/left_fingers':'Left finger pose: interior',
        'component_mse/gesture_pose/interior/right_fingers':'Right finger pose: interior'}
    labels=[friendly[r['metric']] for r in remaining_prediction]
    ys=np.arange(6); vals=[100*r['actual_native_excess']/r['original_native_cap'] for r in remaining_prediction]
    axes[1].barh(ys,vals,color='#c53030');axes[1].set_yticks(ys,labels,fontsize=8);axes[1].invert_yaxis();axes[1].axvline(0,color='black',lw=.8)
    axes[1].set_title('Six improved metrics still miss strict caps');axes[1].set_xlabel('Actual excess / original cap (%)')
    axes[2].barh(['Amplitude','Peak aliases: one event','Temporal components','Face minimum'],[13,4,3,1],color=['#b7791f','#6b46c1','#2b6cb0','#c53030'])
    axes[2].set_title('21 new failures: all lack gradient constraints');axes[2].set_xlabel('Metric predicates')
    fig.suptitle('E377 saved-output CPU attribution | one fixed development case | no new point',fontsize=12)
    fig.savefig(OUT/'saved_failure_attribution_v1.png',dpi=160);plt.close(fig);budget()
    for row in plan['sources'] + plan['protected'] + list(plan['inputs'].values()): c.verify(row,budget)
    report=dict(status='PASS_E377_REAL_SAVED_OUTPUT_CPU_ATTRIBUTION_COMPLETE',CPU_seconds=time.monotonic()-began,CPU_peak_RSS_bytes=peak,
        report_bindings=[c.snapshot(NS+'/'+name,budget)['binding'] for name in ('fixed28_finite_response_attribution_v1.json','new_failure_physical_locations_v1.json','new_amplitude_failures_v1.json','protection_gap_and_actual_outcomes_v1.json','saved_failure_attribution_v1.png')],
        every_original_native_profile_reproduced_exactly=True,all21_new_failures_without_derivative_constraints=True,
        all_six_remaining_failed_improved=True,distinct_peak_events=len(events),unique_floor_cell=bad,
        measured_passing_both_improved=protection['modeled_passing']['both_improved'],unmodeled_passing_partition=protection['unmodeled_passing'],
        new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_parameter_VJPs=0,new_solves=0,new_updates=0,
        no_new_radius_or_weights_or_rescaling=True,no_holdout_read=True,quality='LOCAL_REGRESSION_STOP',training_authorized=False,paper_files_edited=False)
    print(json.dumps(dict(status=report['status'],binding=save('CPU_attribution_review_v1.json',report),CPU_seconds=report['CPU_seconds'])),flush=True)


def run():
    c.framework_free(); plan=load('CPU_attribution_plan_v1.json'); c.require(not (OUT/'CPU_consumed_v1.json').exists(),'One CPU attribution, no retry')
    nonce=uuid.uuid4().hex;save('CPU_consumed_v1.json',dict(parent_pid=os.getpid(),nonce=nonce,direct_human_reply='好按方案进行',automatic_retries=0))
    unused,jobs,closer,support=c.helpers();job=proc=cleanup=construction=None;errors=[];began=time.monotonic()
    def budget():
        c.require(time.monotonic()-began<80 and not (OUT/'STOP.json').exists(),'Independent CPU parent80sec/STOP')
        if job is not None:
            members=job.members();c.require(len(members)<=1 and sum(r['rss_bytes'] for r in members.values())<2<<30,'Owned CPU child count/RSS')
    try:
        try:job=jobs.create_owned_job(check=budget)
        except BaseException as exc:construction=exc;raise
        with (OUT/'CPU_stdout.txt').open('xb') as out,(OUT/'CPU_stderr.txt').open('xb') as err:
            proc=subprocess.Popen([c.BASE,'-I','-S','-B','-X','utf8',str(ROOT/SOURCE),'--worker'],cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',E377_NONCE=nonce),stdout=out,stderr=err,creationflags=4);job.attach_and_resume(proc)
            while proc.poll() is None:budget();time.sleep(.1)
        c.require(proc.returncode==0 and load('CPU_attribution_review_v1.json')['status']=='PASS_E377_REAL_SAVED_OUTPUT_CPU_ATTRIBUTION_COMPLETE','Actual saved-output CPU attribution completed')
    except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
    finally:
        if construction is not None:
            try:job=jobs.recover_failed_job(construction)
            except BaseException as exc:errors.append(dict(type=type(exc).__name__,message=str(exc)))
        if job is not None:cleanup=support.cleanup_original(proc,job,closer.close_original_popen_handle,lambda stage,exc:errors.append(dict(stage=stage,type=type(exc).__name__,message=str(exc))))
        if not cleanup or not cleanup['job_empty'] or not cleanup['job_close']['closed'] or not cleanup['popen_close']['physical_handle_closed'] or cleanup['failure_facts']:errors.append(dict(type='CleanupIncomplete',message='Original CPU Job and process handle must close'))
    report=dict(status='PASS_E377_CPU_ATTRIBUTION_AND_ORIGINAL_RESOURCES_CLOSED' if not errors else 'E377_CPU_ATTRIBUTION_STOP_NO_RETRY',errors=errors,owned_cleanup=cleanup,parent_seconds=time.monotonic()-began,new_GPU_calls=0,new_updates=0,automatic_retries=0)
    print(json.dumps(dict(status=report['status'],binding=save('CPU_outcome_v1.json',report),errors=errors)),flush=True);return int(bool(errors))


if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:sys.exit(run())
    elif sys.argv[1:]==['--worker']:worker()
