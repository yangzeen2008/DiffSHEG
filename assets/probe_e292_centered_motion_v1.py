# -*- coding: utf-8 -*-
"""CPU-only archived-output objective and independent SciPy derivative audit."""
from pathlib import Path
import gc
import importlib.abc
import importlib.machinery
import importlib.util
import json
import math
import sys
import time
import types

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import experimental_rollout_reconstruction_executor_e289_v1 as p

NS = 'logs/e292_centered_motion_audit_20261014'
OUT = ROOT / NS
OBJECTIVE = 'assets/experimental_centered_motion_objective_e292_v1.py'


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True,
                  separators=(',', ':'), allow_nan=False)
        f.write('\n')
    return p.snapshot(NS + '/' + name)['binding']


def main():
    started = time.monotonic()
    p.namespace('trial')
    protocol = p.load('protocol_v1.json')
    new = p.load('worker_result_v1.json')
    old = json.loads((ROOT / 'logs/e286_local_pair_trial_20261014_r3/worker_result_v1.json').read_bytes())
    sources = [p.snapshot(x)['binding'] for x in (
        OBJECTIVE, 'assets/probe_e292_centered_motion_v1.py',
        'utils/rollout_objectives.py', 'datasets/rotation_converter.py',
        'datasets/beat_bvh_layout.py', 'utils/deployment_contract.py')]
    protected = [p.snapshot(x)['binding'] for x in (
        'article/thesis_draft.md', 'article/thesis_draft_2026-10-14_rollout_ablation.md',
        'models/flow_matching.py', 'models/transformer.py', 'trainers/ddpm_beat_trainer.py',
        'logs/e291_activity_objective_audit_20261014/objective_review_v1.json',
        'logs/e289_reconstruction_local_trial_20261014/actual_outcome_v1.json')]
    materials = {x['role']: x for x in protocol['materials']}
    p.verify({k: materials['bank'][k] for k in ('binding', 'identity')})
    for b in (new['raw_binding'], old['raw_binding']):
        p.require(p.snapshot(b['path'])['binding'] == b, 'Bound real archives')
    p.require(not OUT.exists(), 'One fresh offline namespace')
    OUT.mkdir()
    plan = dict(status='FROZEN_CENTERED_MOTION_OUTPUT_AUDIT', source_bindings=sources,
                protected_bindings=protected, bank_binding=materials['bank']['binding'],
                raw_bindings=[new['raw_binding'], old['raw_binding']],
                scopes=['block10', 'full'], groups=['left_arm', 'right_arm',
                'left_fingers', 'right_fingers', 'mouth_jaw', 'other_face'],
                formula='center in time (physical Rpred-Rgt), Frobenius squared/2; '
                        'center normalized facial coefficient residual, mean squared; '
                        'mean six subgroup losses and blocks',
                scaling='rotation matrix geometry and existing face training std; '
                        'no division by target activity; no epsilon or coefficient fitting',
                actual_units=8, actual_scope_cases=16, actual_rows=288,
                controls=['GT_vs_GT', 'static_prediction_vs_dynamic_GT',
                          'real_prediction_vs_static_GT', 'different_static_pose_vs_static_GT',
                          'real_prediction_vs_nearquiet_GT_1e-6'],
                control_scope='full', controls_are_labelled_output_label_cases=True,
                finite_difference_step=1e-4, finite_difference_abs=1e-9,
                finite_difference_rel=2e-6, scalar_abs=1e-12, scalar_rel=1e-10,
                face_gradient_abs=1e-12, gradient_zero=1e-8,
                CPU_cooperative_seconds=120, CPU_cooperative_RSS_bytes=2 << 30,
                model_load=False, GPU=False, updates=0, training_recipe_selected=False,
                criterion='Finite matched/static minima; every tested subgroup has '
                          'nonzero output gradient at collapse and quiet overactivity; '
                          'independent SciPy loss and directional derivative parity',
                limitations='Paired supervised temporal shape, not phase invariant activity '
                            'or a unique speech-to-motion target. Only output gradients; '
                            'no original CFM or model parameter composition tested.')
    plan_binding = save('offline_plan_v1.json', plan)
    sys.path.insert(0, str(ROOT / '.venv/Lib/site-packages'))
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(1)
    p.require(not torch.cuda.is_initialized(), 'CPU only')
    bound = {row['binding']['path']: row for row in protocol['sources']}
    leaves = {}
    for package in ('utils', 'datasets'):
        p.require(package not in sys.modules, 'Fresh bound leaf packages')
        m = types.ModuleType(package)
        m.__package__ = package
        m.__path__ = []
        m.__spec__ = importlib.machinery.ModuleSpec(package, loader=None, is_package=True)
        sys.modules[package] = m
    for path in bound:
        if path.split('/')[0] in ('utils', 'datasets') and path.endswith('.py'):
            name = path[:-3].replace('/', '.')
            leaves[name[:-9] if name.endswith('.__init__') else name] = path
    class Loader(importlib.abc.Loader):
        def create_module(self, spec): return None
        def exec_module(self, module):
            path = leaves[module.__name__]
            p.verify(bound[path])
            module.__file__ = str(ROOT / path)
            exec(compile((ROOT / path).read_bytes(), module.__file__, 'exec'), module.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split('.')[0] not in ('utils', 'datasets'): return None
            p.require(name in leaves and target is None, 'Frozen conversion leaf')
            item = leaves[name]
            return importlib.util.spec_from_file_location(name, str(ROOT / item),
                loader=Loader(), submodule_search_locations=[] if item.endswith('/__init__.py') else None)
    sys.meta_path.insert(0, Finder())
    from utils.rollout_objectives import _groups, CANONICAL_SPINE_NECK_141_JOINTS
    from utils.rollout_stage0_runtime import resident_memory_bytes
    from assets.experimental_centered_motion_objective_e292_v1 import centered_motion_objective
    with np.load(ROOT / materials['bank']['binding']['path'], allow_pickle=False) as z:
        bank = {k: z[k].copy() for k in z.files}
    def read_raw(binding):
        with np.load(ROOT / binding['path'], allow_pickle=False) as z:
            return {k: z[k].copy() for k in z.files if k.endswith('_commit')}
    raws, olds = read_raw(new['raw_binding']), read_raw(old['raw_binding'])
    stats = dict(mean_axis_angle=bank['aa_mean'], std_axis_angle=bank['aa_std'],
                 face_mean=bank['face_mean'], face_std=bank['face_std'])
    gg, fg = _groups(CANONICAL_SPINE_NECK_141_JOINTS)
    groups = [('gesture', k, v) for k, v in gg.items() if k != 'all']
    groups += [('face', k, v) for k, v in fg.items() if k != 'face']
    std = np.maximum(bank['aa_std'].astype(np.float64), .01)
    mean = bank['aa_mean'].astype(np.float64)
    peak = 0
    def budget():
        nonlocal peak
        peak = max(peak, resident_memory_bytes())
        p.require(time.monotonic() - started < 120 and peak <= 2 << 30, 'Cooperative budget')
    def independent(x, y, scope):
        # Independent rotation conversion and reduction; no torch loss calls.
        T = x.shape[1]
        a = Rotation.from_rotvec((x[..., :141]*std+mean).reshape(-1, 3)).as_matrix().reshape(1,T,47,3,3)
        b = Rotation.from_rotvec((y[..., :141]*std+mean).reshape(-1, 3)).as_matrix().reshape(1,T,47,3,3)
        width = 10 if scope == 'block10' else T
        values = []
        face_grad = np.zeros_like(x[..., 141:])
        for start in range(0, T, width):
            for kind, label, ids in groups:
                e = ((a-b)[:, start:start+width, ids] if kind == 'gesture'
                     else (x-y)[:, start:start+width, 141:][:, :, ids])
                e = e-e.mean(axis=1, keepdims=True)
                values.append(float(np.square(e).sum(axis=(-1,-2)).mean()/2
                                    if kind == 'gesture' else np.square(e).mean()))
                if kind == 'face':
                    face_grad[:, start:start+width, ids] = 2*e/(width*len(ids)*6*(T//width))
        return float(np.mean(values)), values, face_grad
    actual, controls, gradients, fd_checks, subgroup_checks = [], [], {}, [], []
    def audit(data, target, mode, label, scope, control=False):
        budget()
        x = torch.from_numpy(data.copy()).double().requires_grad_(True)
        y = torch.from_numpy(target.copy()).double().requires_grad_(True)
        result = centered_motion_objective(x, y, scope=scope, **stats)
        g, gy = torch.autograd.grad(result['loss'], (x, y), allow_unused=True, retain_graph=control)
        p.require(gy is None and torch.isfinite(g).all(), 'Detached target and finite gradient')
        key = label+'_'+mode+'_'+scope
        grad = g.detach().numpy().copy()
        gradients[key] = grad
        reference, ref_rows, face_grad = independent(data, target, scope)
        for row, value in zip(result['rows'], ref_rows):
            p.require(math.isclose(float(row['loss']), value, rel_tol=1e-10, abs_tol=1e-12), 'Independent scalar parity')
        face_err = float(np.abs(face_grad-grad[..., 141:]).max())
        p.require(face_err < 1e-12, 'Independent analytic full facial gradient')
        # Fixed centered difference in each subgroup, along its output gradient.
        for kind, name, ids in groups:
            direction = np.zeros_like(data)
            coordinates = [3*j+k for j in ids for k in range(3)] if kind == 'gesture' else [141+j for j in ids]
            direction[..., coordinates] = grad[..., coordinates]
            norm = float(np.linalg.norm(direction))
            if norm > 1e-12:
                direction /= norm
                h = plan['finite_difference_step']
                plus = independent(data+h*direction, target, scope)[0]
                minus = independent(data-h*direction, target, scope)[0]
                numeric = (plus-minus)/(2*h)
                analytic = float(np.sum(grad*direction))
                error = abs(numeric-analytic)
                p.require(error <= 1e-9+2e-6*abs(analytic), 'Independent subgroup directional derivative')
                fd_checks.append(dict(case=key, group=name, analytic=analytic,
                                      numeric=numeric, absolute_error=error))
        if control and label in ('static_prediction_vs_dynamic_GT', 'real_prediction_vs_static_GT'):
            for row in result['rows']:
                component = torch.autograd.grad(row['loss'], x, retain_graph=True)[0]
                maximum = float(component.abs().max())
                p.require(float(row['loss']) > 0 and maximum > 1e-8,
                          'Every boundary subgroup has useful output direction')
                subgroup_checks.append(dict(case=key, group=row['group'],
                                            loss=float(row['loss']), gradient_maxabs=maximum))
        return dict(mode=mode, stage=label, scope=scope, labelled_control=control,
                    loss=float(result['loss']), output_gradient_maxabs=float(g.abs().max()),
                    output_gradient_L2=float(g.norm()), scalar_rows=len(ref_rows),
                    independent_scalar_loss=reference, face_gradient_max_error=face_err,
                    component_losses=[dict(kind=row['kind'],group=row['group'],start=row['start'],
                                           stop=row['stop'],loss=float(row['loss'])) for row in result['rows']])
    for step in protocol['plan']['arms'][0]['shared']['steps']:
        case = step['case']
        mode = case['mode']
        start, stop = case['score_relative_frames']
        gt = bank['gt_normalized'][0,start:stop][None].astype(np.float64)
        for label in ('initial','original_only','original_plus_rollout','original_plus_rollout_reconstruction'):
            raw = raws if label in ('initial','original_plus_rollout_reconstruction') else olds
            for scope in plan['scopes']:
                actual.append(audit(raw[label+'_'+mode+'_commit'],gt,mode,label,scope))
        baseline = olds['original_only_'+mode+'_commit']
        quiet = np.repeat(gt[:,:1],gt.shape[1],axis=1)
        other_static = np.repeat(baseline[:,:1],gt.shape[1],axis=1)
        for label, data, target in (
            ('GT_vs_GT', gt, gt), ('static_prediction_vs_dynamic_GT', quiet, gt),
            ('real_prediction_vs_static_GT', baseline, quiet),
            ('different_static_pose_vs_static_GT', other_static, quiet),
            ('real_prediction_vs_nearquiet_GT_1e-6', baseline, quiet+1e-6*(gt-quiet))):
            controls.append(audit(data,target,mode,label,'full',True))
        gc.collect()
    p.require(len(actual)==16 and sum(x['scalar_rows'] for x in actual)==288,
              'All archived scopes complete')
    for row in controls:
        if row['stage'] in ('GT_vs_GT','different_static_pose_vs_static_GT'):
            p.require(abs(row['loss'])<1e-12 and row['output_gradient_maxabs']<1e-8,
                      'Matched or constant motion-shape minima')
    with (OUT/'output_cotangents_v1.npz').open('xb') as f:
        np.savez_compressed(f, **gradients)
    for binding in sources+protected+plan['raw_bindings']+[plan['bank_binding']]:
        p.require(p.snapshot(binding['path'])['binding']==binding,'Bound artifacts preserved')
    p.require(not torch.cuda.is_initialized() and 'models' not in sys.modules,'No GPU/model')
    budget()
    review = dict(status='PASS_LOCAL_CENTERED_MOTION_OUTPUT_GRADIENTS_NOT_TRAINING_ADMITTED',
        plan_binding=plan_binding, actual_output_review=actual, labelled_controls=controls,
        boundary_subgroup_checks=subgroup_checks, independent_directional_checks=fd_checks,
        actual_component_rows=288, control_component_rows=60,
        output_VJPs=len(gradients)+len(subgroup_checks), output_gradient_arrays=len(gradients),
        cotangent_binding=p.snapshot(NS+'/output_cotangents_v1.npz')['binding'],
        full_face_gradients_analytic_parity=True, target_detached=True,
        wall_seconds=time.monotonic()-started, observed_RSS_bytes=peak,
        cooperative_budget_NOT_native_stop_proof=True, new_actual_updates=0,
        cumulative_actual_updates=6, GPU=False, model_loaded=False,
        original_CFM_joint_or_parameter_gradient_tested=False,
        training_admitted=False, quality='NOT_EVALUATED', independent_reviewer=False,
        interpretation='The paired temporal target provides a tested local motion direction. '
                       'Finite-difference and constant/quiet controls establish output-level '
                       'behavior only. Centered chordal gesture loss is nonconvex in axis-angle; '
                       'no universal escape guarantee. Absolute static pose deliberately '
                       'unconstrained. Original loss composition, real parameter pullback/cost '
                       'and learning quality remain to be checked.')
    binding=save('objective_review_v1.json',review)
    print(json.dumps(dict(status=review['status'],binding=binding,
        seconds=review['wall_seconds'], VJPs=review['output_VJPs'],
        directional_checks=len(fd_checks), controls=[{k:x[k] for k in
        ('mode','stage','loss','output_gradient_maxabs')} for x in controls])))


if __name__ == '__main__':
    main()
