"""Borrow exact physical auxiliary AST only; no trainer import or lifecycle.

This is a synthetic CPU adapter, not a training implementation. Full-frame,
contiguous known prefixes are required by this fixture's verified profile.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = 'trainers/ddpm_beat_trainer.py'
METHODS = ('_gesture_rotation_matrices', '_gesture_angular_kinematics',
           '_linear_kinematics', '_mean_feature_loss', '_masked_batch_mean',
           '_weighted_gesture_temporal_loss', '_joint_expression_temporal_loss',
           '_reduce_temporal_loss')


def validate_profile(known_mask, valid):
    import torch
    if (known_mask.dtype != torch.bool or known_mask.ndim != 3
            or known_mask.shape[-1] != 192 or valid.shape != known_mask.shape[:2]):
        raise ValueError('Full [B,T,192] Boolean known mask and [B,T] validity required')
    known = known_mask.all(-1)
    if not torch.equal(known_mask, known[..., None].expand_as(known_mask)):
        raise ValueError('Partial-coordinate masks are not admitted by this auxiliary adapter')
    if bool((known[:, 1:] & ~known[:, :-1]).any()):
        raise ValueError('Known frames must form a contiguous prefix')
    if not bool(torch.isfinite(valid).all()) or not bool(((valid == 0) | (valid == 1)).all()):
        raise ValueError('Binary finite valid-frame weights required')
    present = valid.bool()
    if bool((present[:, 1:] & ~present[:, :-1]).any()) or bool((known & ~present).any()):
        raise ValueError('Valid frames must form a prefix and contain every known frame')


def load_auxiliary_methods():
    # Deliberately do not execute module-level trainer imports or __init__.
    tree = ast.parse((ROOT / SOURCE).read_text(encoding='utf-8'), filename=SOURCE)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DDPMTrainer_beat')
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    backward = methods['backward_G']
    fm = next(n for n in backward.body if isinstance(n, ast.If)
              and ast.unparse(n.test) == 'self.opt.flow_matching')
    auxiliary = next(n for n in fm.body if isinstance(n, ast.If)
                     and 'self.opt.add_vel_loss' in ast.unparse(n.test))
    prediction_mask = next(n for n in backward.body if isinstance(n, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == 'prediction_mask' for t in n.targets))
    setup = ast.parse('split_pos = self.opt.split_pos\nloss_logs = OrderedDict()').body
    run = ast.FunctionDef(name='evaluate_auxiliary',
                          args=ast.arguments(posonlyargs=[], args=[ast.arg(arg='self')],
                                             kwonlyargs=[], kw_defaults=[], defaults=[]),
                          body=setup+[prediction_mask, auxiliary, ast.Return(value=ast.Name(id='loss_logs',ctx=ast.Load()))],
                          decorator_list=[])
    unit = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='BorrowedPhysicalAuxiliary',
        bases=[], keywords=[], body=[methods[name] for name in METHODS]+[run], decorator_list=[])], type_ignores=[]))
    # Audit the reachable self-method closure; execution/update entry points are excluded.
    calls={n.func.attr for n in ast.walk(unit) if isinstance(n,ast.Call)
           and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name)
           and n.func.value.id=='self'}
    if calls - set(METHODS) - {'mse_criterion'}:
        raise ValueError('Unexpected auxiliary lifecycle/call closure: '+str(calls))
    import math
    from collections import OrderedDict
    import torch
    from datasets import rotation_converter as rot_cvt
    from utils.prefix_conditioning import (anchor_known_prefix, prediction_frame_mask,
                                         future_derivative_mask, known_frame_mask)
    from utils.temporal_training import (temporal_joint_weights, weighted_vector_mse,
        temporal_frame_weights, expression_temporal_errors, gesture_joint_names,
        topk_temporal_tail_loss, ARM_CHAIN_NAMES)
    namespace=dict(math=math, OrderedDict=OrderedDict, torch=torch, F=torch.nn.functional,
                   rot_cvt=rot_cvt, anchor_known_prefix=anchor_known_prefix,
                   prediction_frame_mask=prediction_frame_mask, future_derivative_mask=future_derivative_mask,
                   known_frame_mask=known_frame_mask,temporal_joint_weights=temporal_joint_weights,
                   weighted_vector_mse=weighted_vector_mse,temporal_frame_weights=temporal_frame_weights,
                   expression_temporal_errors=expression_temporal_errors,gesture_joint_names=gesture_joint_names,
                   topk_temporal_tail_loss=topk_temporal_tail_loss,ARM_CHAIN_NAMES=ARM_CHAIN_NAMES)
    exec(compile(unit,SOURCE,'exec'),namespace)
    import hashlib
    signature=hashlib.sha256(ast.dump(unit,include_attributes=False).encode()).hexdigest()
    return namespace['BorrowedPhysicalAuxiliary'],dict(source=SOURCE, methods=list(METHODS),
        unchanged_original_auxiliary_block=True,ast_sha256=signature,
        lifecycle_methods_imported_or_called=False)
