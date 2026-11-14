"""Independent CPU complete protection column from one actual admitted capture."""
import json
from pathlib import Path


def protect(np,torch,captured,material,protocol,budget,require):
    from assets import probe_e419_direction_resume_v1 as p
    from assets.audit_e376_saved_anchor_fixed_point_v1 import physical_leaves
    from assets.saved_direction_protection_e383_v2 import torch_geometry,scipy_geometry,compare_geometry,assemble
    from scipy.spatial.transform import Rotation
    def read(role):return json.loads((p.ROOT/material[role]['binding']['path']).read_bytes())
    physical_leaves(protocol,budget)
    from utils.rollout_objectives import compute_rollout_objectives,rollout_support
    from assets.experimental_rollout_pair_quality_v1 import profile
    with np.load(p.ROOT/material['bank']['binding']['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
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
    report=assemble(np,forward,independent,contract,read('protection_aliases'),masks,native,p.load('all28_adjoint_and13_primal_review_v1.json'),rules,budget,require)
    report.update(direction_index=protocol['direction_index'],geometry_checks=geometry,
        minimum_independent_principal_log_pi_margin=independent['minimum_log_pi_margin'],
        original_raw_capture_binding=p.load('direction_capture_v1.json')['raw_binding'],
        new_network_or_parameter_derivative_acquisition=False,training_authorized=False)
    return p.save('complete173_and_atomic_protection_v1.json',report)
