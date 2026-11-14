"""One fixed CPU-only saved-output repair; generation and scoring are separate processes.

No model calls, temporal/teacher search, warm starts, retries or training. All
sixteen repairs must finish before the scorer can read opened development labels.
"""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUN = ROOT/'logs/c010_frozen_field_quality_repair_single_20261026T222047Z'
OUT = ROOT/'logs/c010_reference_hand_pose_finite_CPU_20261027'
CE = ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z/enabled_protocol_v1.json'
MANIFEST = ROOT/'logs/c010_arm_opened_bank_adapter_20261024/export_v3/scoring/manifest_v1.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def binding(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def save(name, data):
    with (OUT/name).open('x', encoding='utf8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def verified(b):
    raw = Path(b['path']).read_bytes()
    assert len(raw) == b['bytes'] and hashlib.sha256(raw).hexdigest() == b['sha256'], b['path']
    return raw


def context():
    import numpy as np
    from scipy.spatial.transform import Rotation
    from utils.c010_arm_opened_bank_adapter import layout, skeleton
    generation = read(RUN/'actual_run/generation_result_v1.json')
    assert len(generation['cases']) == 16 and generation['label_payload_reads'] == 0
    old = read(RUN/'final_handoff_v1.json')
    assert old['resources_closed'] and old['actual_updates'] == 0 and old['actual_fields'] == 38400
    channels, names = layout()
    manifest = read(MANIFEST)
    sources, headers = {}, []
    for case in generation['cases']:
        clip = case['identity']['clip']
        if clip in sources:
            continue
        declared = next(r['bvh_header'] for r in manifest['sources'] if r['clip'] == clip)
        source, receipt = skeleton((ROOT/declared['path']).resolve(), channels, names)
        assert receipt == declared
        sources[clip] = source
        headers.append(receipt)
    stats = read(CE)['stats']
    mean = np.load(io.BytesIO(verified(stats['aa_mean'])), allow_pickle=False).astype(np.float64)
    std = np.maximum(np.load(io.BytesIO(verified(stats['aa_std'])), allow_pickle=False).astype(np.float64), .01)
    tree = ast.parse((ROOT/'assets/localize_c010_reported_motion_v1.py').read_text(encoding='utf8'))
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'fk'
            or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'C' for t in n.targets)]
    assert len(keep) == 2
    ns = dict(np=np, Rotation=Rotation)
    exec(compile(ast.fix_missing_locations(ast.Module(body=keep, type_ignores=[])), '<original_FK>', 'exec'), ns)
    return generation, sources, headers, names, stats, mean, std, ns['fk'], ns['C']


def generate():
    assert not OUT.exists(), 'Exclusive new finite CPU scope; no automatic retry'
    import numpy as np
    import psutil
    from scipy.optimize import minimize
    from scipy.spatial.transform import Rotation
    started = time.monotonic()
    peak = 0

    def budget():
        nonlocal peak
        peak = max(peak, psutil.Process().memory_info().rss)
        assert time.monotonic()-started < 300 and peak < 512 << 20, 'CPU300s/RSS512MiB'

    generation, sources, headers, names, stats, mean, std, fk, C = context()
    input_bindings = [binding(p) for p in [__file__, CE, MANIFEST,
        RUN/'actual_run/generation_result_v1.json', RUN/'final_handoff_v1.json',
        ROOT/'assets/localize_c010_reported_motion_v1.py',
        ROOT/'utils/c010_arm_opened_bank_adapter.py', ROOT/'utils/c010_arm_screen_metrics.py',
        ROOT/'utils/c010_es_control_evaluation.py', ROOT/'utils/c010_arm_screen_gate.py',
        ROOT/'utils/c010_es_bound_inputs.py', ROOT/'datasets/beat_bvh_layout.py']]
    input_bindings += list(stats.values()) + [c['arrays_binding'] for c in generation['cases']]
    input_bindings += [binding(RUN/f'actual_run/case_{i:02d}_metrics_v1.json') for i in range(16)]
    for b in input_bindings:
        budget()
        verified(b)
    OUT.mkdir()
    save('plan_v1.json', dict(schema='c010_offline_finite_wrist_pose_plan_v1',
        input_bindings=input_bindings, hierarchy_headers=headers,
        cases=[c['identity'] for c in generation['cases']], cases_count=16, solves=1920,
        variables='9 right-local exponential coordinates, shoulder/arm/forearm, relative to R per frame',
        wrist_local='analytically W_forearm.T @ R_hand_world; hard reference orientation',
        constraint='(wrist point minus R wrist point) / source shoulder-to-wrist bone-length sum = 0',
        objective='equal sum of four squared SO3 local joint distances to saved A; no labels or temporal term',
        solver=dict(method='SLSQP', maxiter=64, ftol=1e-12, analytic_jacobians=True,
                    component_bounds=[-float(np.pi/2), float(np.pi/2)], bounds_are_not_anatomical=True,
                    start='zero delta from R, independently every frame', warm_start=False, retries=0),
        derivative_check=dict(case=0, frame=0, sides=['L','R'], point='half Log(R.T @ A) for upper three joints',
                              central_epsilon=1e-6, absolute_tolerance=1e-6, columns=18),
        geometry_acceptance=dict(position_m=1e-9, orientation_rad=1e-9,
                                 feasible_R_objective_arithmetic_tolerance=1e-10),
        output_dtype='float64; protected168 numeric values exactly copied from float32 A, not dtype/byte identity',
        axis_angle_export='principal SO3 logarithm only for24 arm coordinates',
        score='original full producer,4624 zero-regression cost checks and original five 5-percent core checks vs R',
        scoring_labels='same already-opened16 dev labels, only after generation subprocess exits successfully',
        score_control='reuse original R/A metrics; no baseline recomputation',
        CPU_seconds=300, RSS_bytes=512 << 20, output_bytes=32 << 20,
        new_models=0, new_fields=0, model_AD=0, parameter_updates=0,
        new_self_history_rollout=False, default_change=False, queued_actions=[]))

    def hat(v):
        x, y, z = v
        return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0.]])

    def jr(v):
        t = np.linalg.norm(v)
        H = hat(v)
        a = .5-t*t/24+t**4/720 if t < 1e-4 else (1-np.cos(t))/(t*t)
        b = 1/6-t*t/120+t**4/5040 if t < 1e-4 else (t-np.sin(t))/t**3
        return np.eye(3)-a*H+b*(H@H)

    armids = {s:[names.index(s+n) for n in ('Shoulder','Arm','Arm1','Hand')] for s in ('L','R')}
    active = np.array([3*j+k for ids in armids.values() for j in ids for k in range(3)])
    protected = np.setdiff1d(np.arange(192), active)
    assert len(active) == 24 and len(protected) == 168
    cases, derivative, solve_rows = [], [], []
    try:
        for i, case in enumerate(generation['cases']):
            budget()
            source = sources[case['identity']['clip']]
            with np.load(io.BytesIO(verified(case['arrays_binding'])), allow_pickle=False) as z:
                R, A = (z[t+'_committed'][0] for t in ('reference','composite'))
            assert R.shape == A.shape == (60,192) and R.dtype == A.dtype == np.float32
            assert np.array_equal(R[:,protected], A[:,protected])
            aar = (R[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
            aaa = (A[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
            lr, wr, pr = fk(aar, source)
            la, _, _ = fk(aaa, source)
            repaired = A.astype(np.float64)
            repaired_aa = aaa.copy()
            for side, ids in armids.items():
                nodes = [source['joint_nodes'][j] for j in ids]
                assert all(source['nodes'][nodes[j]]['parent'] == nodes[j-1] for j in range(1,4))
                offsets = [C@np.array(source['nodes'][n]['offset'])/100 for n in nodes[1:]]
                length = sum(np.linalg.norm(v) for v in offsets)
                parent = source['nodes'][nodes[0]]['parent']
                for frame in range(60):
                    budget()
                    ref = C@lr[frame,nodes]@C.T
                    desired = C@la[frame,nodes]@C.T
                    origin, parentrot = pr[frame,nodes[0]], wr[frame,parent]
                    targetp, targetrot = pr[frame,nodes[-1]], wr[frame,nodes[-1]]

                    def evaluate(x):
                        delta = x.reshape(3,3)
                        U = ref[:3]@Rotation.from_rotvec(delta).as_matrix()
                        W, points = [], [origin]
                        rot = parentrot
                        for j in range(3):
                            rot = rot@U[j]
                            W.append(rot)
                            points.append(points[-1]+rot@offsets[j])
                        wrist = W[-1].T@targetrot
                        full = np.concatenate((U,wrist[None]))
                        logs = Rotation.from_matrix(desired.transpose(0,2,1)@full).as_rotvec()
                        objective = float(np.sum(logs**2))
                        gradient, jac = [], []
                        for j in range(3):
                            J = jr(delta[j])
                            gradient.append(J.T@(2*logs[j]-W[j].T@targetrot@(2*logs[3])))
                            body = np.cross(W[j].T, points[-1]-points[j]).T/length
                            jac.append(body@J)
                        return objective, np.concatenate(gradient), (points[-1]-targetp)/length, np.concatenate(jac,axis=1), full

                    if i == 0 and frame == 0:
                        x = (.5*Rotation.from_matrix(ref[:3].transpose(0,2,1)@desired[:3]).as_rotvec()).ravel()
                        analytic = evaluate(x)
                        for k in range(9):
                            d = np.eye(9)[k]*1e-6
                            p, m = evaluate(x+d), evaluate(x-d)
                            oe = abs((p[0]-m[0])/2e-6-analytic[1][k])
                            ce = float(np.max(np.abs((p[2]-m[2])/2e-6-analytic[3][:,k])))
                            derivative.append(dict(side=side,column=k,objective_error=oe,constraint_error=ce))
                            assert max(oe,ce) < 1e-6, 'New finite solver derivative check'
                    zero = np.zeros(9)
                    baseline = evaluate(zero)[0]
                    sol = minimize(lambda x:evaluate(x)[0],zero,jac=lambda x:evaluate(x)[1],
                        method='SLSQP',bounds=[(-np.pi/2,np.pi/2)]*9,
                        constraints=[dict(type='eq',fun=lambda x:evaluate(x)[2],jac=lambda x:evaluate(x)[3])],
                        callback=lambda x:budget(),options=dict(maxiter=64,ftol=1e-12,disp=False))
                    final = evaluate(sol.x)
                    row = dict(case=i,side=side,frame=frame,success=bool(sol.success),status=int(sol.status),
                        message=str(sol.message),iterations=int(sol.nit),objective=final[0],R_feasible_objective=baseline,
                        position_residual_m=float(np.linalg.norm(final[2])*length),
                        component_bound_max=float(np.max(np.abs(sol.x))))
                    solve_rows.append(row)
                    assert sol.success and np.isfinite(sol.x).all(), row
                    assert row['position_residual_m'] <= 1e-9 and final[0] <= baseline+1e-10, row
                    physical = Rotation.from_matrix(C.T@final[4]@C).as_rotvec()
                    repaired_aa[frame,ids] = physical
            repaired[:,:141][:,active] = ((repaired_aa.reshape(60,141)-mean)/std)[:,active]
            assert np.isfinite(repaired).all() and np.array_equal(repaired[:,protected],A[:,protected])
            _, wk, pk = fk((repaired[:,:141]*std+mean).reshape(60,47,3),source)
            residual = {}
            for side, ids in armids.items():
                hand = source['joint_nodes'][ids[-1]]
                pe = np.linalg.norm(pk[:,hand]-pr[:,hand],axis=1)
                re = Rotation.from_matrix(wr[:,hand].transpose(0,2,1)@wk[:,hand]).magnitude()
                assert pe.max() <= 1e-9 and re.max() <= 1e-9
                residual[side] = dict(max_position_m=float(pe.max()),max_orientation_rad=float(re.max()))
            path = OUT/f'case_{i:02d}_repaired_v1.npz'
            np.savez_compressed(path,repaired_committed=repaired)
            cases.append(dict(index=i,identity=case['identity'],output=binding(path),protected_values_equal=True,
                              final_FK_readback=residual))
            print(json.dumps(dict(case=i,completed_solves=len(solve_rows),seconds=round(time.monotonic()-started,2))),flush=True)
        assert len(cases) == 16 and len(solve_rows) == 1920 and len(derivative) == 18
        for b in input_bindings:
            budget()
            verified(b)
        assert 'torch' not in sys.modules
        result = dict(status='OFFLINE_FINITE_OUTPUT_COMPLETE_NOT_A_MODEL_ROLLOUT',cases=cases,
            solves=solve_rows,derivative_readback=derivative,CPU_seconds=time.monotonic()-started,
            peak_RSS_bytes=peak,new_models=0,new_fields=0,model_AD=0,parameter_updates=0,
            labels_read=0,old_score_recomputations=0,queued_actions=[])
        save('generation_result_v1.json',result)
        assert sum(p.stat().st_size for p in OUT.iterdir()) < 32 << 20
        print(json.dumps(dict(status=result['status'],seconds=result['CPU_seconds'],solves=len(solve_rows))),flush=True)
    except Exception as exc:
        save('generation_failure_v1.json',dict(status='FINITE_GENERATION_STOP',error=repr(exc),
            cases_complete=cases,solves=solve_rows,derivative_readback=derivative,
            labels_read=0,new_models=0,parameter_updates=0,retries=0,queued_actions=[]))
        raise


def score():
    import numpy as np
    from utils.c010_es_bound_inputs import BoundInputs
    from utils.c010_arm_screen_metrics import produce
    from utils.c010_es_control_evaluation import _core, _costs
    import psutil
    started = time.monotonic()
    assert not (OUT/'quality_result_v1.json').exists() and not (OUT/'generation_failure_v1.json').exists()
    plan = read(OUT/'plan_v1.json')
    generated_binding = binding(OUT/'generation_result_v1.json')
    generated = json.loads(verified(generated_binding))
    assert generated['status'] == 'OFFLINE_FINITE_OUTPUT_COMPLETE_NOT_A_MODEL_ROLLOUT' and len(generated['cases']) == 16
    assert len(generated['solves']) == 1920 and generated['labels_read'] == 0
    for b in plan['input_bindings']:
        verified(b)
    for c in generated['cases']:
        verified(c['output'])
    receipts = []
    def budget():
        assert time.monotonic()-started < 300 and psutil.Process().memory_info().rss < 2 << 30
    reader = BoundInputs(read(RUN/'enabled_protocol_v1.json'),check_budget=budget,read_receipt=receipts.append)
    rows, versus_A, clips, seeds = {}, {}, [], {}
    for case,capture in zip(read(RUN/'actual_run/generation_result_v1.json')['cases'],generated['cases']):
        budget()
        i = capture['index']
        assert capture['identity'] == case['identity']
        old = read(RUN/f'actual_run/case_{i:02d}_metrics_v1.json')['tracks']
        label = reader.development_label(case['identity'])
        with np.load(io.BytesIO(verified(capture['output'])),allow_pickle=False) as z:
            prediction = z['repaired_committed']
        metrics = produce(prediction,label['target'],label['statistics'],label['source'],
                          conditions_sha256=case['conditions_sha256'],noise_sha256=case['noise_sha256'])
        assert metrics['target_sha256'] == old['reference']['target_sha256'] == old['composite']['target_sha256']
        save(f'case_{i:02d}_metrics_v1.json',dict(identity=case['identity'],track='offline_hand_pose_repair',metrics=metrics))
        key = (case['identity']['clip'],case['identity']['seed'])
        rows[key] = dict(baseline=old['reference'],candidate=metrics,protected_values_equal=capture['protected_values_equal'])
        versus_A[key] = dict(baseline=old['composite'],candidate=metrics,protected_values_equal=capture['protected_values_equal'])
        if key[0] not in clips:
            clips.append(key[0]);seeds[key[0]]=[]
        seeds[key[0]].append(key[1])
        print(json.dumps(dict(scored=i,labels=reader.payload_reads)),flush=True)
    core = _core(rows,clips,seeds)
    regressions,differences = _costs(rows,'baseline','candidate')
    ar,ad = _costs(versus_A,'baseline','candidate')
    assert len(differences) == len(ad) == 4624 and reader.payload_reads == 16
    details = dict(K_vs_R=dict(regressions=regressions,all_cost_differences=differences),
                   K_vs_A=dict(regressions=ar,all_cost_differences=ad))
    save('all_original_cost_differences_v1.json',details)
    summary = lambda rr,dd:dict(regressions=len(rr),improved=sum(d['delta'] < 0 for d in dd),
        exact_equal=sum(d['delta'] == 0 for d in dd),
        by_profile={p:dict(regressions=sum(d['delta'] > 0 for d in dd if d['metric'].startswith(p+'/')),
                         improved=sum(d['delta'] < 0 for d in dd if d['metric'].startswith(p+'/')))
                    for p in ('native173','segment_errors','world_hand_errors')})
    result = dict(status='DEVELOPMENT_SCREEN_PASS_ONLY' if not regressions and all(c['passed'] for c in core) else 'JOINT_QUALITY_STOP',
        evidence='offline FP64 saved-output processing; no new model/self-history generation',
        generation_binding=generated_binding,K_vs_R=dict(core=core,costs=summary(regressions,differences)),
        K_vs_A=dict(core_tradeoff_only=_core(versus_A,clips,seeds),costs=summary(ar,ad)),
        label_receipts=receipts,label_payloads=reader.payload_reads,old_score_recomputations=0,
        new_candidate_scores=16,new_models=0,new_fields=0,model_AD=0,parameter_updates=0,
        CPU_seconds=time.monotonic()-started,cost_differences_binding=binding(OUT/'all_original_cost_differences_v1.json'),
        naturalness='NOT_MEASURED',contact='NOT_MEASURED',default_change=False,queued_actions=[])
    for b in plan['input_bindings']:
        budget();verified(b)
    verified(generated_binding)
    import torch
    assert not torch.cuda.is_initialized() and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules)
    save('quality_result_v1.json',result)
    print(json.dumps({k:result[k] for k in ('status','K_vs_R','K_vs_A','CPU_seconds')},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['generate','score'],required=True)
    args = parser.parse_args()
    (generate if args.mode == 'generate' else score)()
