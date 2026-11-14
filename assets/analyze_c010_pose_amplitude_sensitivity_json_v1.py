"""Existing scalar CSVs and source AST only. No production imports or arrays."""
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/c010_pose_amplitude_sensitivity_JSON_20261109_v1'
QUALITY = ROOT/'logs/c010_shared_audio_receiver_CPU_20261109_v1'
SIGNED = ROOT/'logs/c010_current_four_corner_signed_support_CPU_20261109_v2'
ALIASES = {'EE': 'D00', 'AA': 'D11', 'AE': 'D10', 'EA': 'D01'}
PAIRS = [('AE', 'EE'), ('EA', 'EE'), ('EA', 'AE'), ('AA', 'AE'), ('AA', 'EA'), ('AA', 'EE')]

def bind(p):
    b = p.read_bytes()
    return dict(path=str(p), bytes=len(b), sha256=hashlib.sha256(b).hexdigest())

def mean(xs):
    xs = list(xs)
    return math.fsum(xs)/len(xs)

def main():
    started = time.monotonic()
    OUT.mkdir(exist_ok=False)
    def save(name, value):
        with (OUT/name).open('x', encoding='utf-8') as f:
            json.dump(value, f, indent=2, allow_nan=False)
    def table(name, rows):
        with (OUT/name).open('x', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    save('scope.json', dict(question='Do existing original pose costs bound same-group SO3 amplitude error, and does lower pose cost force lower realized amplitude error?',
        unit='Existing scalar descriptive analysis plus metric-space proof; no new motion measurements',
        retained='All40 cases,5 gesture groups,7 supports and6 original comparisons',
        forbidden='Arrays,GT/weight payloads,production execution/import,models,gradients,physical,Q,remote,new budget',
        algebra='|A(P)-A(T)| <= sqrt(mean_nonself(e_i+e_j)^2) <= 2*sqrt((n-1)/n*E); E=mean(e_i^2)',
        block_rule='E_block <= min(6*E_full,3*E_matching30,pi^2); not measured block pose',
        no_candidate_or_gate_change=True))
    input_bindings = []
    for root, manifest_name, filename in [
        (QUALITY, 'analysis/archive_manifest.json', 'analysis/all_17340_costs.csv'),
        (SIGNED, 'final_delivery_manifest.json', 'analysis/all_2240_current_signed_amplitudes.csv')]:
        m = json.loads((root/manifest_name).read_text('utf-8'))
        expected = {b['path']: b for b in m['files']}
        p = root/filename; actual = bind(p); assert actual == expected[str(p)]
        input_bindings.append(actual)
    plan = json.loads((QUALITY/'plan.json').read_text('utf-8'))
    sources = ['utils/rollout_objectives.py', 'utils/c010_arm_screen_metrics.py',
               'utils/c010_es_control_evaluation.py', 'utils/c010_auxiliary_bundle_quality_v1.py']
    excerpts = []
    for name in sources:
        p = ROOT/name; b = bind(p); assert b['sha256'] == plan['source_bindings'][name]
        input_bindings.append(b); src = p.read_text('utf-8'); tree = ast.parse(src)
        wanted = {'_physical', '_groups', 'rollout_support', '_summarize', '_amplitude', 'compute_rollout_objectives', '_core'}
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef) and n.name in wanted:
                excerpts.append(dict(path=name, function=n.name, start=n.lineno, stop=n.end_lineno,
                    source=ast.get_source_segment(src, n), AST_sha256=hashlib.sha256(ast.dump(n, include_attributes=False).encode()).hexdigest()))
    save('source_and_input_bindings.json', dict(inputs=input_bindings,source=bind(Path(__file__)),production_source_imported=False))
    save('source_excerpts.json', excerpts)
    with (QUALITY/'analysis/all_17340_costs.csv').open(encoding='utf-8-sig',newline='') as f: costs=list(csv.DictReader(f))
    assert len(costs)==17340
    values={}
    for r in costs:
        for column, track_column in [('baseline','baseline_track'),('candidate','candidate_track')]:
            key=(r['clip'],int(r['seed']),r[track_column],r['metric']); v=float(r[column]); assert math.isfinite(v)
            if key in values: assert values[key]==v
            else: values[key]=v
    with (SIGNED/'analysis/all_2240_current_signed_amplitudes.csv').open(encoding='utf-8-sig',newline='') as f: amplitudes=list(csv.DictReader(f))
    assert len(amplitudes)==2240
    rows=[]; full={}
    for r in amplitudes:
        if r['kind']!='gesture_pairwise_rms_radians': continue
        clip=r['source']; seed=int(r['seed']); track=r['track']; group=r['group']; n=int(r['stop'])-int(r['start'])
        E=values[clip,seed,track,'native173/component_mse/gesture_pose/full/'+group]
        if n==60:
            E_upper=E; pose_source='exact_original_full60_group_MSE'; segment_E=None
        else:
            assert n==10
            label='first_0:30' if int(r['stop'])<=30 else 'later_30:60'
            segment_E=values[clip,seed,track,'segment_errors/gesture_pose/'+label+'/'+group]
            E_upper=min(6*E,3*segment_E,math.pi**2); pose_source='nonnegative_subset_bound_not_measured_block_pose'
        bound=min(2*math.sqrt((n-1)/n*E_upper),math.pi*math.sqrt((n-1)/n))
        error=float(r['absolute_error']); assert error==abs(float(r['prediction'])-float(r['target']))
        assert error<=bound+1e-12 # numerical consistency only; no original gate tolerance change
        row=dict(case_id=r['case_id'],source=clip,seed=seed,track=track,alias=ALIASES[track],group=group,
            span=r['span'],start=int(r['start']),stop=int(r['stop']),original_full_pose_MSE=E,
            matching30_pose_MSE=segment_E,pose_MSE_upper_bound=E_upper,pose_support=pose_source,
            original_amplitude_absolute_error=error,amplitude_error_upper_bound=bound,
            bound_slack=bound-error,error_over_upper_bound=error/bound if bound else None,
            original_prediction_amplitude=float(r['prediction']),original_target_amplitude=float(r['target']))
        rows.append(row)
        if n==60: full[clip,seed,track,group]=row
    assert len(rows)==1400 and len(full)==200
    table('all_1400_pose_amplitude_bounds.csv',rows)
    groups=sorted({r['group'] for r in rows}); cases=sorted({(r['source'],r['seed']) for r in rows})
    assert len(groups)==5 and len(cases)==10
    paired=[]; panel=[]
    for cand,base in PAIRS:
        for group in groups:
            subset=[]
            for clip,seed in cases:
                a=full[clip,seed,base,group]; b=full[clip,seed,cand,group]
                row=dict(comparison=cand+'_vs_'+base,source=clip,seed=seed,group=group,
                    baseline_pose_MSE=a['original_full_pose_MSE'],candidate_pose_MSE=b['original_full_pose_MSE'],
                    pose_MSE_delta=b['original_full_pose_MSE']-a['original_full_pose_MSE'],
                    baseline_amplitude_MAE=a['original_amplitude_absolute_error'],candidate_amplitude_MAE=b['original_amplitude_absolute_error'],
                    amplitude_absolute_error_delta=b['original_amplitude_absolute_error']-a['original_amplitude_absolute_error'],
                    lower_pose_with_worse_amplitude=b['original_full_pose_MSE']<a['original_full_pose_MSE'] and b['original_amplitude_absolute_error']>a['original_amplitude_absolute_error'])
                paired.append(row); subset.append(row)
            p0=math.sqrt(mean(x['baseline_pose_MSE'] for x in subset));p1=math.sqrt(mean(x['candidate_pose_MSE'] for x in subset))
            a0=mean(x['baseline_amplitude_MAE'] for x in subset);a1=mean(x['candidate_amplitude_MAE'] for x in subset)
            panel.append(dict(comparison=cand+'_vs_'+base,group=group,baseline_pooled_pose_RMS=p0,candidate_pooled_pose_RMS=p1,
                baseline_amplitude_MAE=a0,candidate_amplitude_MAE=a1,pose_RMS_delta=p1-p0,amplitude_MAE_delta=a1-a0,
                lower_pose_with_worse_amplitude=p1<p0 and a1>a0,
                casewise_conflict_count=sum(x['lower_pose_with_worse_amplitude'] for x in subset),
                independent_population_confirmation=False))
    assert len(paired)==300 and len(panel)==30
    table('all_300_same_group_paired_full60_changes.csv',paired);table('all_30_group_panel_changes.csv',panel)
    # Analytic coaxial SO3 witness on two frames, all angles strictly inside pi.
    a=.2; c=.4
    witness=dict(status='ANALYTIC_METRIC_COUNTEREXAMPLE_NOT_MOTION_CANDIDATE',frames=2,
        GT_angles=[-a,a],candidate_A_angles=[-a+c,a+c],candidate_B_angles=[0,0],
        pose_MSE_A=c*c,pose_MSE_B=a*a,GT_and_A_amplitude=math.sqrt(2)*a,B_amplitude=0,
        amplitude_error_A=0,amplitude_error_B=math.sqrt(2)*a,
        conclusion='Lower exact pose MSE and lower pose-derived upper bound coexist with larger amplitude error; common left rotation preserves pair distances')
    assert witness['pose_MSE_B']<witness['pose_MSE_A'] and max(abs(x) for x in witness['candidate_A_angles'])<math.pi
    save('analytic_counterexample.json',witness)
    summary=[]
    for track in ALIASES:
        for span in ['full','block']:
            sub=[r for r in rows if r['track']==track and r['span']==span]
            summary.append(dict(track=track,alias=ALIASES[track],span=span,rows=len(sub),
                maximum_error_over_bound=max(r['error_over_upper_bound'] or 0 for r in sub),minimum_bound_slack=min(r['bound_slack'] for r in sub)))
    save('result.json',dict(status='COMPLETE_POSE_AMPLITUDE_FINITE_SENSITIVITY_NOT_NEW_QUALITY',
        H_EXISTING_FULL_GROUP_POSE_COST_SUFFICIENT_FOR_FINITE_BOUND=True,
        H_LOWER_POSE_ERROR_FORCES_LOWER_AMPLITUDE_ERROR=False,
        all_bounds_consistent=True,bound_rows=1400,exact_full60_pose_rows=200,subset_bound_block_rows=1200,
        paired_rows=300,panel_rows=30,casewise_lower_pose_worse_amplitude=sum(r['lower_pose_with_worse_amplitude'] for r in paired),
        panel_lower_pose_worse_amplitude=sum(r['lower_pose_with_worse_amplitude'] for r in panel),
        summaries=summary,original_gate='ALL6_REGRESSION_STOP_UNCHANGED',
        absent_statistics=['Exact group-specific block10 pose MSE for tighter block bound','Mean per-frame geodesic norm for sharper triangle bound','Signed pair-distance perturbation/correlation for predictive amplitude-change attribution'],
        existing_statistics_sufficient_for_conservative_bound=True,absent_statistics_do_not_authorize_array_read=True,
        bridge_target_to_own_rollout_guarantee=False,world_FK_or_naturalness_or_coordination_guarantee=False,
        historical_UNKNOWN_and_runtime_limits='PRESERVED',new_arrays_models_gradients_physical_Q_remote=0,
        analysis_seconds=time.monotonic()-started))
    assert time.monotonic()-started<15
    save('analysis_manifest.json',dict(files=[bind(q) for q in sorted(OUT.rglob('*')) if q.is_file()],source=bind(Path(__file__))))
    print(json.dumps(dict(status='COMPLETE_SCALAR_SENSITIVITY',bounds=1400,case_conflicts=sum(r['lower_pose_with_worse_amplitude'] for r in paired),panel_conflicts=sum(r['lower_pose_with_worse_amplitude'] for r in panel),summaries=summary)))

if __name__=='__main__': main()
