"""Audit shoulder-relative wrist amplitude and derivatives on four frozen predictions."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_world_wrist_position_identification as prior

pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_v1007_vs_v973_cost_audit_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '61d9c10a3dfdaf5141863c281aab4bec4d1c8a4857a933d0fe45723d52c7b6b2'
LIMIT = 45
WARM_STATE, WARM_SHA = prior.WARM_STATE, prior.WARM_SHA
OUT = ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_shoulder_relative_wrist_audit_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_SHOULDER_RELATIVE_WRIST_AUDIT'


def analyze(trajectories, candidate, stats, anchors, metric, deps):
    from itertools import combinations
    from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as replay

    np, fk = deps['np'],deps['fk']
    mean,std = stats[0],np.maximum(stats[1],.01)
    skeleton = anchors['skeleton']
    names = deps['names']
    root,wrist = [skeleton['joint_nodes'][names.index(n)] for n in ('RArm','RHand')]
    original = trajectories[RIGHT]
    v973 = np.load(pair.read_bound(anchors['v973_binding']),allow_pickle=False)
    four = replay.restore_fourfold(original,(mean,std),skeleton,deps)
    motions = {'right_history':original,'fourfold':four,'v973':v973,'v1007':candidate}
    hashes = {name:pair.array_hash(m) for name,m in motions.items()}
    pair.require(hashes['fourfold']==anchors[989]['fourfold_array_sha256'] and
                 hashes['v973']==anchors[989]['candidate_array_sha256'] and
                 hashes['v1007']==anchors[1007]['edited_array_sha256'],'Exact frozen arrays')
    points = {name:fk((m[:,:141].astype(np.float64)*std+mean).reshape(60,47,3),skeleton)[2][:,[root,wrist]]
              for name,m in motions.items()}
    common = points['right_history'][:,0]
    pair.require(all(np.array_equal(p[:,0],common) and np.isfinite(p).all() for p in points.values()),
                 'Finite exact common shoulder root translation')
    pair.require(all(np.array_equal(m[:,141:],original[:,141:]) for m in motions.values()),
                 'Unchanged expression')
    world = {name:p[:,1] for name,p in points.items()}
    relative = {name:p-common for name,p in world.items()}

    def measure(key, common_vector, world_vectors, relative_vectors, units):
        common_energy = float(np.square(common_vector).sum(axis=1).mean())
        rows = {}
        for name in motions:
            w,r = world_vectors[name],relative_vectors[name]
            world_energy = float(np.square(w).sum(axis=1).mean())
            relative_energy = float(np.square(r).sum(axis=1).mean())
            cross = float(2*(common_vector*r).sum(axis=1).mean())
            pair.require(abs(world_energy-relative_energy-common_energy-cross)<1e-8,'Additive energy closure')
            rows[name] = dict(world_rms=float(np.sqrt(world_energy)),relative_rms=float(np.sqrt(relative_energy)),
                              world_energy=world_energy,relative_energy=relative_energy,cross=cross)
        pairs = []
        for base,edit in combinations(motions,2):
            a,b = rows[base],rows[edit]
            dw,dr,dc = (b[k]-a[k] for k in ('world_energy','relative_energy','cross'))
            pair.require(abs(dw-dr-dc)<1e-8,'Paired energy difference closure')
            delta_world,delta_relative = (b[k]-a[k] for k in ('world_rms','relative_rms'))
            reversal = bool(delta_world*delta_relative<0 and min(abs(delta_world),abs(delta_relative))>1e-9)
            pairs.append(dict(base=base,edit=edit,world_rms_delta=delta_world,relative_rms_delta=delta_relative,
                              world_energy_delta=dw,relative_energy_delta=dr,cross_delta=dc,reversal=reversal))
        return dict(metric=key,units=units,count=len(common_vector),common_energy=common_energy,rows=rows,pairs=pairs,
                    world_order=sorted(motions,key=lambda name:rows[name]['world_rms']),
                    relative_order=sorted(motions,key=lambda name:rows[name]['relative_rms']))

    amplitude = {}
    for lo,hi in ((40,50),(0,60)):
        i,j = (v+lo for v in np.triu_indices(hi-lo,1))
        def pairs_in_cm(track):
            return 100*(track[j]-track[i])
        amplitude[f'{lo}:{hi}'] = measure('pairwise_amplitude',pairs_in_cm(common),
            {k:pairs_in_cm(p) for k,p in world.items()},{k:pairs_in_cm(p) for k,p in relative.items()},'cm')
    derivatives = {}
    for order in (1,2,3):
        masks = deps['support']('cold_start',order)['masks']
        for label in ('interior','seam'):
            mask = masks[label].numpy()
            def difference(track):
                return (np.diff(track,n=order,axis=0)/metric.DT**order)[mask]
            key = f'D{order}_{label}'
            derivatives[key] = measure(key,difference(common),{k:difference(p) for k,p in world.items()},
                                       {k:difference(p) for k,p in relative.items()},f'm/s^{order}')
    previous = anchors[1011]
    for span,values in previous['amplitude_rms_cm'].items():
        measured = [amplitude[span]['rows'][k]['world_rms'] for k in ('v973','v1007')]
        pair.require(np.allclose(measured,values,rtol=0,atol=1e-10),'v1011 world amplitude parity')
    pair.require(abs(derivatives['D3_interior']['rows']['v1007']['world_rms']-
                     derivatives['D3_interior']['rows']['v973']['world_rms']-
                     previous['proximal']['derivatives']['3']['interior']['nodes']['RHand']['rms_delta'])<1e-10,
                 'v1011 world D3 parity')
    main = {**amplitude,'D3_interior':derivatives['D3_interior']}
    reversals = [dict(metric=k,**row) for k,cell in main.items() for row in cell['pairs'] if row['reversal']]
    return dict(case='04000/1234',prediction_hashes=hashes,amplitude=amplitude,derivatives=derivatives,
                primary_reversals=reversals,hypothesis_supported=bool(reversals),face_unchanged=True,
                reference='RArm translation only, fixed global axes',actual_coordination='UNKNOWN',
                shoulder_relative_target_error='UNKNOWN',actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v1011 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    pair.require(pair.file_hash(WARM_STATE)==WARM_SHA,'Frozen v861 published scores')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_shoulder_relative_wrist_audit.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, extra_references=('v861 right history','v861 baseline window','v861 own window'), warm_scores=admission.digest(WARM_STATE),
        hypothesis='Removing common RArm translation reverses at least one pairwise prediction ordering for next-window or full amplitude or interior D3 RMS.',
        controls='Compare the same four frozen arrays with world and translation-relative wrist tracks. Reproduce v1011 world metrics and prove each paired squared-energy difference via common-root cross terms.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop','ik_angular_pose_bound_first_attempt_stop','native_ulp_first_attempt_stop','native_ulp_second_attempt_stop','release_witness_first_attempt_stop'):
            pair.read_bound(state[key])
        for binding in state['sidecar_artifacts'].values():
            pair.read_bound(binding)
        score_state = joint.read(scores.SCORES)
        versions = {1011:state}
        for version in range(1010,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (989,1007,1011)}
        anchors['v973_binding'] = state['sidecar_artifacts']['reference_float64.npy']
        previous = versions[935]
        for _ in range(20):
            previous = med.bound_json(previous['source_state'])
        evidence = med.bound_json(previous['claim'])['evidence']
        states = {875: med.bound_json(evidence['history_tradeoff']['state'])}
        for version in range(874, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        info = pair.admission()
        _, _, right, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        trajectories = {BASE:np.concatenate((own[:30], base[30:]), axis=0), OWN:own, RIGHT:right}
        saved = np.load(pair.read_bound(score_state['diagnostic_capture_bindings']['04000']), allow_pickle=False)
        pair.require(np.array_equal(saved, trajectories[BASE]), 'Exact v839 baseline capture')
        audit = med.bound_json(evidence['history']['evidence'])
        plan = med.bound_json(med.bound_json(state['contract'])['result'])
        pair.require(audit['capture'] == receipt and receipt['draws'][1] == plan['design']['draws'] and
                     pair.array_hash(right[40:50]) == plan['design']['native_commit_sha256'], 'Exact open capture identities')
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        anchors['skeleton'] = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        candidate = right.astype(np.float64)
        raw = np.asarray(anchors[1007]['physical_axis_angle_updates_rad'])
        pair.require(raw.shape==(4,3,3) and np.isfinite(raw).all(),'Frozen saved joint updates')
        mean,std = stats[0],np.maximum(stats[1],.01)
        for k,name in enumerate((*JOINTS,'RHand')):
            idx = deps['names'].index(name)
            dims = slice(3*idx,3*(idx+1))
            candidate[list(FRAMES),dims] = (raw[:,k]-mean[dims])/std[dims]
        pair.require(pair.array_hash(candidate)==anchors[1007]['edited_array_sha256'],'Exact v1007 replay')
        warm_state = joint.read(WARM_STATE)
        warm_fixture = med.bound_json(med.bound_json(warm_state['source_state'])['result'])
        pair.require(warm_fixture['anchor_sha256']==receipt['file_sha256'],'v861 anchor file identity')
        anchors[861] = med.bound_json(warm_state['result'])
        result = analyze(trajectories,candidate,stats,anchors,metric,deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_SHOULDER_RELATIVE_WRIST_AUDIT', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
