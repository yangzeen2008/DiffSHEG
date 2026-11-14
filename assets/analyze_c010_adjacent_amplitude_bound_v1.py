"""Current scalar-only adjacent-angle/amplitude necessary bounds.

No numerical framework, arrays, model, motion export, or scoring calls.
"""
import ast,csv,hashlib,json,math,statistics,time
from pathlib import Path

ROOT=Path.cwd()
OUT=ROOT/'logs/c010_adjacent_amplitude_bound_JSON_20261108_v1'
CAPS=ROOT/'logs/c010_current_complete_metrics_decision_CPU_20261108_v1/analysis/all_8670_cost_comparisons.csv'
SIGNED=ROOT/'logs/c010_current_signed_amplitude_CPU_20261108_v1/result.json'
SOURCE=ROOT/'datasets/rotation_converter.py'
SUPPORT=ROOT/'utils/rollout_objectives.py'
SCORER=ROOT/'utils/c010_arm_screen_metrics.py'

def dump(path,data):
    with path.open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,allow_nan=False)

def main():
    started=time.monotonic()
    OUT.mkdir(exist_ok=False)
    bindings=[dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (CAPS,SIGNED,SOURCE,SUPPORT,SCORER)]
    expected=json.loads(SIGNED.read_text(encoding='utf-8'))
    assert expected['status']=='COMPLETE_CURRENT_SIGNED_AMPLITUDE_NOT_QUALITY_ADMISSION'
    raw_sources=json.loads((ROOT/'logs/c010_i_at_derivative_attribution_JSON_20261108_v1/metrics/val_chain_00000_seed_1234_E9.json').read_text(encoding='utf-8'))['frozen_math_bindings']
    assert bindings[2]['sha256']==raw_sources['datasets/rotation_converter.py']
    assert bindings[3]['sha256']==raw_sources['utils/rollout_objectives.py']
    plan=dict(question='Do the original per-case max adjacent-angle non-increase constraints themselves obstruct the 5% arm amplitude-error goals?',
        scope='10 fixed cases x 2 arms x (full60 + 6 block10), all covered without selecting cases',
        novelty='Necessary bound for any SO3 trajectory satisfying this constraint subset, distinct from the historical finite saved-selector pool.',
        assumptions='Real-arithmetic SO3 principal geodesic; original reported float caps/targets are inputs, not an independently certified floating-point motion witness.',
        interval_upper='A <= sqrt(2/N^2 * sum(s<t) min(pi, sum(edge_caps[s+1:t]))^2)',
        error_lower='abs(A-GT) >= max(GT-upper,0)',
        analytic_witness='Same-axis rotations with theta_i=lambda*cumulative_caps_i; lambda=GT/sqrt(2*Var(cumulative_caps)); valid if lambda<=1 and theta_range<=pi.',
        model_calls=0,new_arrays=0,optimizer_updates=0,output_bytes=2*1024**2,wall_seconds=30,
        original_quality_gate_unchanged=True,input_bindings=bindings)
    dump(OUT/'plan.json',plan)
    try:
        # Confirm the inspected implementation uses nonnegative real quaternions
        # before atan2 and the original cold-start velocity seam support.
        tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
        fs={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
        qa=fs['quaternion_to_axis_angle']
        calls=[n.func.id for n in ast.walk(qa) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
        assert 'standardize_quaternion' in calls
        assert 'nonnegative real' in ast.get_docstring(fs['standardize_quaternion'])
        source_snippets={k:ast.get_source_segment(SOURCE.read_text(encoding='utf-8'),fs[k]) for k in ('quaternion_to_axis_angle','standardize_quaternion','matrix_to_axis_angle')}
        dump(OUT/'source_semantics.json',dict(principal_quaternion_sign_confirmed=True,functions=source_snippets,
            original_support='cold_start velocity: destination frames 1..59; seams30,40,50; other edges interior',
            geometry='SO3 principal rotation angle norm, upper diameter pi; not body-component acceleration triangle inequality'))
        cap={}
        for row in csv.DictReader(CAPS.open(encoding='utf-8-sig',newline='')):
            if row['comparison']!='A_vs_E9' or not row['metric'].startswith('native173/max_adjacent_angle_radians/'):continue
            _,_,region,group=row['metric'].split('/')
            if group not in ('left_arm','right_arm'):continue
            cap[(row['clip'],int(row['seed']),group,region)]=float(row['baseline'])
        assert len(cap)==60
        amps=[r for r in expected['rows'] if r['track']=='E9' and r['group'] in ('left_arm','right_arm')]
        assert len(amps)==140
        results=[]
        for r in amps:
            assert time.monotonic()-started<30
            c={region:cap[(r['clip'],r['seed'],r['group'],region)] for region in ('full','interior','seam')}
            assert all(math.isfinite(v) and 0<=v<=math.pi+1e-12 for v in c.values())
            assert c['full']==max(c['interior'],c['seam'])
            n=r['stop']-r['start']
            edges=[min(c['full'],c['seam' if i in (30,40,50) else 'interior']) for i in range(r['start']+1,r['stop'])]
            q=[0.]
            for v in edges:q.append(q[-1]+v)
            pair_energy=math.fsum(min(math.pi,math.fsum(edges[s:t]))**2 for s in range(n) for t in range(s+1,n))*2/n**2
            upper=math.sqrt(pair_energy)
            assert r['prediction']<=upper+1e-12,'Existing E9 must respect its own necessary bound'
            unwrapped=math.sqrt(2*statistics.pvariance(q))
            G=r['target']
            lam=G/unwrapped if unwrapped else None
            witness=(lam is not None and lam<=1 and lam*q[-1]<=math.pi) or G==0
            predicted_by_witness=(lam*unwrapped if lam is not None else 0) if witness else None
            if witness:assert abs(predicted_by_witness-G)<1e-14
            results.append(dict(clip=r['clip'],seed=r['seed'],group=r['group'],span=r['span'],start=r['start'],stop=r['stop'],
                max_full=c['full'],max_interior=c['interior'],max_seam=c['seam'],
                E9_amplitude=r['prediction'],target_amplitude=G,E9_absolute_error=r['absolute_error'],
                amplitude_upper=upper,GT_minus_upper=G-upper,error_lower=max(G-upper,0),
                real_arithmetic_same_axis_witness=witness,witness_edge_scale=lam,
                witness_angle_range=lam*q[-1] if lam is not None else None,
                floating_point_motion_verified=False))
        summaries=[]
        for group in ('left_arm','right_arm'):
            full=[r for r in results if r['group']==group and r['span']=='full']
            base=statistics.fmean(r['E9_absolute_error'] for r in full)
            lower=statistics.fmean(r['error_lower'] for r in full)
            summaries.append(dict(group=group,cases=10,E9_MAE=base,original_five_percent_target_MAE=.95*base,
                necessary_MAE_lower=lower,target_excluded_by_necessary_bound=lower>.95*base,
                full_GT_outside_upper=sum(r['GT_minus_upper']>0 for r in full),
                full_single_span_witnesses=sum(r['real_arithmetic_same_axis_witness'] for r in full)))
        with (OUT/'all_140_bounds.csv').open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
        report=dict(status='COMPLETE_NECESSARY_BOUND_NOT_QUALITY_OR_GLOBAL_FEASIBILITY',
            input_rows=140,summaries=summaries,GT_outside_upper=sum(r['GT_minus_upper']>0 for r in results),
            minimum_upper_minus_GT=min(-r['GT_minus_upper'] for r in results),
            single_span_analytic_witnesses=sum(r['real_arithmetic_same_axis_witness'] for r in results),
            missing_joint_constraints='No simultaneous full/block, pose, jerk, expression, FK, physical feasibility, model reachability, or all2890-cost certification.',
            model_calls=0,array_reads=0,new_motions=0,new_scores=0,
            elapsed_seconds=time.monotonic()-started,original_quality_decision_unchanged=True)
        dump(OUT/'result.json',report)
        print(json.dumps(report))
    except BaseException as exc:
        dump(OUT/'STOP.json',dict(error=repr(exc),elapsed_seconds=time.monotonic()-started,model_calls=0,array_reads=0))
        raise

if __name__=='__main__':main()
