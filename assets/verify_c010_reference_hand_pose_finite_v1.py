"""Independent CPU readback of new finite artifacts, with quaternion FK and saved metrics only."""
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets.repair_c010_reference_hand_pose_finite_v1 import OUT, RUN, context, read, save, binding, verified


def main():
    import numpy as np
    from scipy.spatial.transform import Rotation
    start = time.monotonic()
    plan = read(OUT/'plan_v1.json')
    for b in plan['input_bindings']:
        verified(b)
    generation, sources, headers, names, stats, mean, std, unused_fk, C = context()
    actual = read(OUT/'generation_result_v1.json')
    quality = read(OUT/'quality_result_v1.json')
    verified(quality['generation_binding'])
    details = json.loads(verified(quality['cost_differences_binding']))
    assert len(actual['solves']) == 1920 and all(s['success'] for s in actual['solves'])
    assert len(actual['derivative_readback']) == 18
    assert actual['labels_read'] == 0 and quality['label_payloads'] == 16
    assert len(quality['label_receipts']) == 16
    active = [3*names.index(s+n)+k for s in ('L','R') for n in ('Shoulder','Arm','Arm1','Hand') for k in range(3)]
    protected = np.setdiff1d(np.arange(192),active)

    # Independent quaternion composition/application: does not call the matrix FK.
    def quaternion_fk(aa,source):
        n = len(source['nodes'])
        local = [Rotation.identity(60) for _ in range(n)]
        for j,node in enumerate(source['joint_nodes']):
            local[node] = Rotation.from_rotvec(aa[:,j])
        world, points = [], []
        for i,node in enumerate(source['nodes']):
            parent = node['parent']
            if parent < 0:
                world.append(local[i]); points.append(np.zeros((60,3)))
            else:
                world.append(world[parent]*local[i])
                points.append(points[parent]+world[parent].apply(np.tile(np.asarray(node['offset'])/100,(60,1))))
        return world, np.stack(points,axis=1)

    geometry, saved = [], []
    for i,(case,output) in enumerate(zip(generation['cases'],actual['cases'])):
        assert case['identity'] == output['identity']
        with np.load(io.BytesIO(verified(case['arrays_binding'])),allow_pickle=False) as z:
            R,A = (z[t+'_committed'][0] for t in ('reference','composite'))
        with np.load(io.BytesIO(verified(output['output'])),allow_pickle=False) as z:
            assert z.files == ['repaired_committed']
            K = z['repaired_committed']
        assert K.dtype == np.float64 and K.shape == (60,192) and np.isfinite(K).all()
        assert np.array_equal(K[:,protected],R[:,protected]) and np.array_equal(K[:,protected],A[:,protected])
        source = sources[case['identity']['clip']]
        aa = [(x[:,:141].astype(np.float64)*std+mean).reshape(60,47,3) for x in (R,A,K)]
        ref,combo,new = [quaternion_fk(x,source) for x in aa]
        for side in ('L','R'):
            hand = source['joint_nodes'][names.index(side+'Hand')]
            descendants = []
            for node in source['joint_nodes']:
                ancestor = node
                while ancestor >= 0 and ancestor != hand:
                    ancestor = source['nodes'][ancestor]['parent']
                if ancestor == hand:
                    descendants.append(node)
            assert len(descendants) == 19
            pe = np.linalg.norm(new[1][:,hand]-ref[1][:,hand],axis=-1)
            re = (ref[0][hand].inv()*new[0][hand]).magnitude()
            subtree = max(float(np.linalg.norm(new[1][:,n]-ref[1][:,n],axis=-1).max()) for n in descendants)
            subrot = max(float((ref[0][n].inv()*new[0][n]).magnitude().max()) for n in descendants)
            assert pe.max() <= 1e-9 and re.max() <= 1e-9 and subtree <= 1e-9 and subrot <= 1e-9
            ids = [names.index(side+n) for n in ('Shoulder','Arm','Arm1','Hand')]
            U = [Rotation.from_rotvec(x[:,ids].reshape(-1,3)) for x in aa]
            R_distance = np.square((U[1].inv()*U[0]).magnitude()).reshape(60,4).sum(axis=1)
            K_distance = np.square((U[1].inv()*U[2]).magnitude()).reshape(60,4).sum(axis=1)
            recorded = [s for s in actual['solves'] if s['case'] == i and s['side'] == side]
            assert len(recorded) == 60
            assert np.max(np.abs(K_distance-np.array([s['objective'] for s in recorded]))) < 1e-12
            assert np.max(K_distance-R_distance) <= 1e-10
            geometry.append(dict(case=i,side=side,max_wrist_position_m=float(pe.max()),
                max_wrist_orientation_rad=float(re.max()),max_19_joint_subtree_position_m=subtree,
                max_19_joint_subtree_orientation_rad=subrot,
                summed_distance_to_A_ratio=float(K_distance.sum()/R_distance.sum())))
        metric = read(OUT/f'case_{i:02d}_metrics_v1.json')
        assert metric['identity'] == case['identity']
        m = metric['metrics']
        header = json.dumps(dict(shape=list(K.shape),dtype='float64-le'),sort_keys=True).encode('ascii')
        assert m['capture_sha256'] == hashlib.sha256(header+K.astype('<f8').tobytes(order='C')).hexdigest()
        old = read(RUN/f'actual_run/case_{i:02d}_metrics_v1.json')['tracks']
        assert m['target_sha256'] == old['reference']['target_sha256'] == old['composite']['target_sha256']
        assert m['conditions_sha256'] == case['conditions_sha256'] and m['noise_sha256'] == case['noise_sha256']
        saved.append(dict(R=old['reference'],A=old['composite'],K=m,identity=case['identity']))
    # Every saved cost and gate delta, no producer recomputation or label reads.
    for other in ('R','A'):
        block = details['K_vs_'+other]
        expected = []
        for row in saved:
            for profile in ('native173','segment_errors','world_hand_errors'):
                for key,v in row[other][profile].items():
                    b = row['K'][profile][key]
                    expected.append(dict(clip=row['identity']['clip'],seed=row['identity']['seed'],
                        metric=profile+'/'+key,baseline=v,candidate=b,delta=b-v))
        assert expected == block['all_cost_differences'] and len(expected) == 4624
        assert [d for d in expected if d['delta'] > 0] == block['regressions']
        cores = quality['K_vs_R']['core'] if other == 'R' else quality['K_vs_A']['core_tradeoff_only']
        for core in cores:
            field = core['metric']
            def value(track):
                if field.startswith('gesture_jerk/'):
                    vals = [r[track]['self_motion'][field]['prediction_energy'] for r in saved]
                elif field == 'combined_arm_pose_RMS':
                    vals = [math.fsum(r[track]['native173']['component_mse/gesture_pose/full/'+s]
                                     for s in ('left_arm','right_arm'))/2 for r in saved]
                else:
                    vals = [r[track]['native173'][field] for r in saved]
                # Exactly2 seeds/source; independent equal pooled mean, with math.fsum.
                avg = math.fsum(vals)/16
                return math.sqrt(avg) if field.startswith('gesture_jerk/') or field == 'combined_arm_pose_RMS' else avg
            a,b = value(other),value('K')
            assert math.isclose(a,core['baseline'],rel_tol=1e-14) and math.isclose(b,core['candidate'],rel_tol=1e-14)
            assert core['passed'] == (a > 0 and b <= .95*a)
    world = [d for d in details['K_vs_R']['all_cost_differences'] if d['metric'].startswith('world_hand_errors/')]
    biggest = max(world,key=lambda d:abs(d['delta']))
    world_report = dict(exact_original_regressions=sum(d['delta'] > 0 for d in world),
        max_abs_delta_by_field={field:max(abs(d['delta']) for d in world if d['metric'].split('/')[1] == field)
                                 for field in sorted({d['metric'].split('/')[1] for d in world})},
        largest_mixed_units_delta=biggest,not_a_new_tolerance_or_gate=True)
    assert quality['status'] == ('DEVELOPMENT_SCREEN_PASS_ONLY' if
        not details['K_vs_R']['regressions'] and all(c['passed'] for c in quality['K_vs_R']['core']) else 'JOINT_QUALITY_STOP')
    assert 'torch' not in sys.modules
    result = dict(status='INDEPENDENT_SAVED_FINITE_READBACK_PASS',geometry=geometry,
        verified_cost_deltas=9248,verified_core_values=20,quaternion_FK_states=16*3*60,
        world_numerical_residuals=world_report,labels_read=0,old_score_recomputations=0,new_models=0,
        parameter_updates=0,CPU_seconds=time.monotonic()-start,queued_actions=[])
    save('independent_readback_v1.json',result)
    print(json.dumps(dict(status=result['status'],geometry_max={k:max(r[k] for r in geometry) for k in
        ('max_wrist_position_m','max_wrist_orientation_rad','max_19_joint_subtree_position_m','max_19_joint_subtree_orientation_rad')},
        world=world_report,seconds=result['CPU_seconds']),ensure_ascii=False))


if __name__ == '__main__':
    main()
