"""Bind the frozen arm objective to actual dual-rollout output, no optimizer.

Targets enter only after run() returns. This module supplies neither a model
loader nor an owner, update loop, training authorization or quality certificate.
Optional head_gradients() is part of a future caller-owned execution, never an
automatically launched diagnostic. Real E9 gradients remain unmeasured here.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time

import torch

from utils import c010_arm_screen_gate as gate

ROOT=Path(__file__).resolve().parents[1]
FIELDS=('gesture_pose','gesture_velocity','gesture_acceleration','gesture_jerk')
STATS=('aa_mean','aa_std','face_mean','face_std')
MATH_BINDINGS={
    'utils/rollout_objectives.py':'0767097d742430bb0723ee1a25cb34e27edac1114a91ec21c7d9fb0558ccf3c5',
    'datasets/rotation_converter.py':'282b2e40f4895c318a15e9b66a2807485044b50d4e094748b4c18332683c072c',
    'datasets/beat_bvh_layout.py':'3c25fdb70704be3246392311ff484688bd512c425d0ef49b74b6a98e8a6afc79',
    'utils/deployment_contract.py':'b0403e496b9ca6cc42a16226398a6328d240ec122cdd735f658c222c195df453',
}


def training_identity(identity):
    gate.require(isinstance(identity,dict) and set(identity)=={'clip','seed','source_speaker_id','window_indices'}, 'One explicit training identity')
    plan=gate.load_protocol()
    matches=[r for r in plan['data']['train'] if r['clip']==identity['clip']]
    gate.require(len(matches)==1 and type(identity['seed']) is int and type(identity['source_speaker_id']) is int,
                 'Frozen train source only; developer/evaluation cases are not training inputs')
    row=matches[0]
    gate.require(identity['seed']==row['noise_seed'] and identity['source_speaker_id']==row['source_speaker_id']
                 and identity['window_indices']==row['window_indices']
                 and all(type(v) is int for v in identity['window_indices']), 'Frozen training source/seed/indices mismatch')
    gate.require(plan['loss']['coefficient_each']==.125 and plan['loss']['support']=='full only'
                 and plan['loss']['GT_enters_forward'] is False, 'Frozen endpoint loss definition')
    return json.loads(json.dumps(identity))


def training_label_loader(scoring_directory, identity):
    """Construct a lazy reader without opening a label or manifest now."""
    identity=training_identity(identity)
    folder=Path(scoring_directory).resolve()
    def load():
        manifest=json.loads((folder/'manifest_v1.json').read_text('utf8'))
        gate.require(manifest.get('schema')=='c010_arm_opened_labels_manifest_v1','Opened-label manifest required')
        rows=[r for r in manifest['cases'] if r['identity']==identity and r['role']=='residual_training']
        gate.require(len(rows)==1,'One frozen training label binding')
        row=rows[0]; path=(folder/row['path']).resolve()
        gate.require(path.parent==folder and path.suffix=='.json' and path.stat().st_size<=5<<20,'Bounded label path inside scoring directory')
        raw=path.read_bytes()
        gate.require(len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'],'Bound label changed')
        return json.loads(raw)
    return load


def _head_state(executor):
    # Small residual only; never export a full parent vector or VJP.
    return [(p,p._version,p.detach().clone()) for p in executor.residual.parameters()]


def _same_head(snapshot):
    gate.require(all(p._version==version and torch.equal(p.detach(),value) for p,version,value in snapshot),
                 'Residual changed while endpoint graph was live')


def _loss(prediction, labels, identity):
    gate.require(isinstance(labels,dict) and set(labels)=={'schema','origin','identity','target','statistics','source'}
                 and labels['schema']=='c010_arm_zero_update_labels_v1' and labels['origin']=='prospective_capture'
                 and labels['identity']==identity,'Exact bound training labels, supplied only after generation')
    gate.require(prediction.shape==(1,60,192) and prediction.dtype==torch.float32
                 and torch.isfinite(prediction).all(),'Actual unique committed60 FP32 prediction required')
    target=torch.as_tensor(labels['target'],device=prediction.device,dtype=prediction.dtype).detach().clone()
    gate.require(target.shape==(60,192) and torch.isfinite(target).all(),'Finite normalized60-frame target')
    statistics=labels['statistics']
    gate.require(isinstance(statistics,dict) and set(statistics)==set(STATS),'Four explicit normalization statistics')
    for path,expected in MATH_BINDINGS.items():
        gate.require(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,'Bound physical loss source changed: '+path)
    if 'datasets' not in sys.modules:
        from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
        route_dataset_leaves()
    from utils.rollout_objectives import compute_rollout_objectives
    result=compute_rollout_objectives(prediction,target[None],unit_kind='cold_start',dt=1/15,
        mean_axis_angle=statistics['aa_mean'],std_axis_angle=statistics['aa_std'],
        face_mean=statistics['face_mean'],face_std=statistics['face_std'],amplitude_block_frames=10)
    # No all-joint term, no face/finger loss, no duplicated seam/interior sum.
    # Original helper diagnostics are not used as a new quality report.
    components={key:.5*(result['group_losses'][key]['full']['left_arm']+
                          result['group_losses'][key]['full']['right_arm']) for key in FIELDS}
    loss=.125*torch.stack(tuple(components.values())).sum()
    gate.require(loss.ndim==0 and loss.requires_grad and torch.isfinite(loss),'Finite live endpoint objective required')
    return loss,components


@dataclass
class ArmEndpointUnit:
    executor: object
    rollout: dict
    loss: torch.Tensor
    components: dict
    identity: dict
    head_snapshot: list
    deadline: float
    cancelled: object
    gradient_consumed: bool=False

    def head_gradients(self):
        """Return only small-head derivatives once; never assign .grad or step.

        Owner-wide call/resource limits remain the caller's responsibility.
        Checkpoint replay retains the executor's original deadline/cancellation.
        """
        gate.require(not self.gradient_consumed,'Endpoint graph can be consumed once only')
        self.gradient_consumed=True
        gate.require(time.monotonic()<self.deadline and (self.cancelled is None or not self.cancelled()),'Endpoint unit deadline/cancelled')
        _same_head(self.head_snapshot); self.executor._unchanged_parents()
        params=tuple(self.executor.residual.parameters())
        gate.require(all(p.grad is None for p in params),'No stale head .grad buffer')
        grads=torch.autograd.grad(self.loss,params,allow_unused=False,retain_graph=False,create_graph=False)
        gate.require(all(torch.isfinite(g).all() for g in grads),'Nonfinite actual endpoint-to-head gradient; stop before any update')
        norm=torch.sqrt(sum(g.double().square().sum() for g in grads))
        gate.require(torch.isfinite(norm) and norm>0,'No finite nonzero small-head update direction')
        _same_head(self.head_snapshot); self.executor._unchanged_parents()
        gate.require(all(p.grad is None for p in params),'Derivative readout must not write .grad')
        gate.require(time.monotonic()<self.deadline and (self.cancelled is None or not self.cancelled()),'Endpoint unit deadline/cancelled after derivative')
        return dict(gradients=tuple(g.detach() for g in grads),gradient_L2=float(norm.cpu()),
                    counts_live=self.rollout['counts'],optimizer_created=False,optimizer_updates=0,
                    status='DERIVATIVE_READOUT_ONLY_NOT_TRAINING_OR_QUALITY_ADMISSION')


def generate_arm_endpoint_unit(executor, feature_windows, *, identity, load_labels,
                               deadline_monotonic, cancelled=None):
    """Generate first, request labels second, form four-term loss third.

    Calling this function builds a graph and runs the real executor. It is not
    automatically called on import and does not load models or apply updates.
    Label callback order is enforced here; external caller data access is not
    authenticated. Features retain the executor's GT/motion-side-channel ban.
    """
    from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor,make_noise_schedule
    gate.require(isinstance(executor,ArmDualTrajectoryExecutor),'Original dual executor required')
    identity=training_identity(identity)
    gate.require(callable(load_labels),'Lazy post-generation label provider required')
    snapshot=_head_state(executor)
    noises=make_noise_schedule(1,identity['seed'],device=executor.device)
    rollout=executor.run(feature_windows,noises,deadline_monotonic=deadline_monotonic,cancelled=cancelled,build_graph=True)
    _same_head(snapshot)
    gate.require(time.monotonic()<deadline_monotonic and (cancelled is None or not cancelled()),'Stop before label read')
    labels=load_labels()  # Never accepted by executor.run or its field features.
    _same_head(snapshot)
    with torch.enable_grad():
        loss,components=_loss(rollout['candidate_committed'],labels,identity)
    gate.require(time.monotonic()<deadline_monotonic,'Endpoint loss deadline')
    return ArmEndpointUnit(executor,rollout,loss,components,identity,snapshot,deadline_monotonic,cancelled)
