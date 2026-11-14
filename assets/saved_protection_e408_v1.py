"""Original real-array structure and unchanged complete physical expressions."""
import json
from pathlib import Path
ROOT=Path(__file__).absolute().parents[1]
def verify_capture_structure(np, captured, archive, normals, spec, protocol, budget, require, *, direction_index=0):
    """Actual observations only; no generated/fake tangent accepted by preflight."""
    primal = {k[7:]: v for (k, v) in captured.items() if k.startswith('primal_')}
    tangent = {k[8:]: v for (k, v) in captured.items() if k.startswith('tangent_')}
    expected = {k[16:]: v for (k, v) in archive.items() if k.startswith('fixed_candidate_')}
    require(len(captured) == 22 and set(primal) == set(expected) and (len(primal) == 13) and (len(tangent) == 9), 'All22 actual arrays, no partial capture')
    require(set(tangent) == {'committed', *[f'window_{i}' for i in range(4)], *[f'prefix_{i}' for i in range(4)]}, 'All nine actual floating tangents')
    for (name, p) in primal.items():
        budget()
        old = expected[name]
        require(p.shape == old.shape and p.dtype == old.dtype and (p.tobytes() == old.tobytes()), 'Exact raw primal parity with original E346 on all13 arrays')
    for (name, t) in tangent.items():
        require(t.shape == primal[name].shape and t.dtype == primal[name].dtype and np.isfinite(t).all(), 'Complete finite actual tangent with original dtype')
    require(not tangent['prefix_0'].any() and (not primal['prefix_0'].any()) and (not primal['mask_0'].any()), 'Initial constant empty history only')
    for i in range(4):
        mask = primal[f'mask_{i}']
        require(np.array_equal(tangent[f'window_{i}'][mask], tangent[f'prefix_{i}'][mask]), 'Known tangent identity')
        if i:
            require(np.array_equal(tangent[f'prefix_{i}'][:, :20], tangent[f'window_{i - 1}'][:, 10:30]), 'All three internal history tangents live')
    require(np.array_equal(tangent['committed'], np.concatenate([tangent['window_0'][:, :30]] + [tangent[f'window_{i}'][:, 20:30] for i in range(1, 4)], axis=1)), 'Exact tangent commit assembly')
    return dict(primal_arrays_exact=13, internal_history_tangents_checked=3, all22_arrays_checked=True)

def protect(np,torch,captured,material,protocol,budget,require,original28,capture_binding):
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    from assets.saved_direction_protection_e383_v2 import torch_geometry,scipy_geometry,compare_geometry,assemble
    from scipy.spatial.transform import Rotation
    def read(role):return json.loads((ROOT/material[role]['binding']['path']).read_bytes())
    physical_leaves(protocol,budget)
    from utils.rollout_objectives import compute_rollout_objectives,rollout_support
    from assets.experimental_rollout_pair_quality_v1 import profile
    with np.load(ROOT/material['bank']['binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    y=captured['primal_committed'];v=captured['tangent_committed'];truth=bank['gt_normalized'][0,:60][None].astype(np.float64)
    stats=dict(mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'])
    with torch.no_grad():native=profile(compute_rollout_objectives(torch.from_numpy(y),torch.from_numpy(truth),unit_kind='cold_start',dt=1/15,amplitude_block_frames=10,**stats)['metrics'])
    contract=read('protection_contract');rules=read('protection_numeric_plan')
    require(len(native)==173 and all(native[r['metric']]==r['E346_value'] for r in contract['native_guard_rows']),
        'Exact same original173 native values, never a new quality outcome')
    forward=torch_geometry(np,torch,y,v,truth,bank,budget,require)
    independent=scipy_geometry(np,Rotation,y,v,truth,bank,budget,require)
    geometry=compare_geometry(np,forward,independent,rules,budget,require)
    masks={i:{k:t.numpy().copy() for k,t in rollout_support('cold_start',i)['masks'].items()} for i in range(4)}
    report=assemble(np,forward,independent,contract,read('protection_aliases'),masks,native,original28,rules,budget,require)
    report.update(direction_index=protocol['direction_index'],geometry_checks=geometry,
        minimum_independent_principal_log_pi_margin=independent['minimum_log_pi_margin'],
        original_raw_capture_binding=capture_binding,
        new_network_or_parameter_derivative_acquisition=False,training_authorized=False)
    return report
