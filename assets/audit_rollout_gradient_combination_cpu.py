"""Freeze and execute only a tiny synthetic CPU gradient-combination contract.

There is no CUDA/remote/checkpoint/data loader. An exclusive output directory
contains the pre-execution protocol, raw synthetic gradients and a GPU design
draft. The latter is deliberately not an admitted executable GPU protocol.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.flow_matching import FlowMatching
from utils.rollout_objectives import COMPONENTS, compute_rollout_objectives
from utils.rollout_stage0 import run_stage0_rollout
from utils.rollout_stage0_runtime import nested_tensor_hash, ResourceGuard
from utils.rollout_gradient_combination import (
    ENGINEERING_COEFFICIENTS, ENGINEERING_RECIPE_ID, compare_parameter_gradients,
    cpu_state_hash, evaluate_two_branch_zero_update,
)


PRIOR = 'bvh_output/root_motion_validation/principal_v5_temporalA/'
PUBLIC_DEPENDENCIES = (
    PRIOR + 'rollout_tail_v1/remote_run_v1/science_summary.json',
    PRIOR + 'rollout_tail_v1/remote_run_v1/independent_review.json',
    PRIOR + 'rollout_tail_v1/remote_run_v1/final_cost_summary.json',
    PRIOR + 'rollout_stage0_v1/protocol.json',
    'logs/rollout_tail_remote_20260928/next_step_design_review.md',
)
RUNTIME_DEPENDENCIES = (
    'assets/audit_rollout_gradient_combination_cpu.py',
    'utils/rollout_gradient_combination.py',
    'tests/regression/rollout_gradient_combination_checks.py',
    'models/flow_matching.py', 'utils/rollout_stage0.py', 'utils/rollout_objectives.py',
    'utils/rollout_stage0_runtime.py', 'utils/window_stitching.py',
    'utils/motion_metrics.py', 'utils/rotation_repair.py', 'utils/prefix_conditioning.py',
    'datasets/rotation_converter.py', 'datasets/beat_bvh_layout.py', 'utils/deployment_contract.py',
)


class SyntheticCombinationField(torch.nn.Module):
    """Two-channel BN/dropout/history fixture, never a trained architecture."""
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor([.06, .08], dtype=torch.float64))
        self.bias = torch.nn.Parameter(torch.tensor([.01, -.015], dtype=torch.float64))
        self.history_gain = torch.nn.Parameter(torch.tensor(.12, dtype=torch.float64))
        self.connected_zero = torch.nn.Parameter(torch.tensor(.9, dtype=torch.float64))
        self.unused = torch.nn.Parameter(torch.tensor(.7, dtype=torch.float64))
        self.bn = torch.nn.BatchNorm1d(2).double()
        self.dropout = torch.nn.Dropout(.35)
        self.opt = SimpleNamespace(expression_only=False, expCondition_gesture_only=None, gesture_only=False)
        self.train()
        self.dropout.eval()  # Restore the caller's mixed submodule modes.

    def forward(self, state, timesteps=None, audio_emb=None, y=None, **kwargs):
        state = state.to(self.scale.dtype)
        normalized = self.bn(state.transpose(1, 2)).transpose(1, 2)
        history = torch.where(y['outpainting_mask'], y['gt'], 0).sum(dim=1, keepdim=True) / 20
        self.opt.expression_only = True  # Real guard must restore branch options.
        return (self.scale * self.dropout(normalized) + self.history_gain * history
                + self.bias + .01 * audio_emb[..., :1] + self.connected_zero * torch.zeros_like(state))


def synthetic_adam(model):
    """Populate deterministic complete toy Adam tensors without any update."""
    optimizer = torch.optim.Adam(model.parameters(), lr=.0001)
    for index, parameter in enumerate(model.parameters()):
        optimizer.state[parameter] = {'step': torch.tensor(1510.),
                                      'exp_avg': torch.full_like(parameter, .001 * (index + 1)),
                                      'exp_avg_sq': torch.full_like(parameter, .01 * (index + 1))}
    return optimizer


def original_loss_builder(model):
    """Train BN plus nonzero dropout and all three seeded RNG streams."""
    state = torch.randn(4, 34, 2, dtype=torch.float64)
    audio = torch.full((4, 34, 1), random.random() + float(np.random.rand()), dtype=torch.float64)
    prefix = {'gt': torch.zeros_like(state), 'outpainting_mask': torch.zeros_like(state, dtype=torch.bool)}
    output = model(state, audio_emb=audio, y=prefix)
    # A synthetic original scalar, not the research trainer's final_loss.
    return output.square().mean() + .03 * output.mean()


def synthetic_features(count):
    return [{'audio_emb': torch.full((1, 34, 1), .1 * index, dtype=torch.float64),
             'length': torch.tensor([34]), 'person_id': torch.ones(1, 1),
             'add_cond': {'pretrain_aud_feat': torch.zeros(1, 34, 1)}, 'pe_type': 'synthetic'}
            for index in range(count)]


def synthetic_sampler():
    return FlowMatching(SimpleNamespace(fm_sample_steps=50, fm_solver='rk4', fm_prefix_condition=True,
                                        fm_transition_blend=0, fm_rotation_speed_limit_deg=0,
                                        fm_rotation_smoothing_strength=0))


def expand_motion(value):
    """Map two toy channels to small synthetic 141-AA/51-face coordinates."""
    gesture = value[..., :1] * torch.linspace(.004, .012, 141, dtype=value.dtype)
    face = value[..., 1:] * torch.linspace(.006, .018, 51, dtype=value.dtype)
    return torch.cat((gesture, face), dim=-1)


def synthetic_target(frames, start):
    t = torch.arange(start, start + frames, dtype=torch.float64).reshape(1, frames, 1)
    return expand_motion(torch.cat((.2 * torch.sin(.11 * t), .1 * torch.cos(.07 * t)), dim=-1))


def make_rollout_builder(mode, seed=144123, *, guarded=False):
    def build(model):
        count = 4 if mode == 'cold_start' else 5
        budget = {'wall_time_seconds': 600, 'host_rss_bytes': 4 << 30, 'cuda_allocated_bytes': 0}
        guard = ResourceGuard(budget, 'cpu') if guarded else None
        # The production sampler uses the current default dtype for its initial
        # noise/prefix template. Match the double fixture rather than introduce
        # float32 history casts into a purported double-precision contract.
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            rollout = run_stage0_rollout(synthetic_sampler(), model, synthetic_features(count), shape=(1, 34, 2),
                                        branch=mode, mode='checkpoint', seed=seed, device='cpu',
                                        before_forward=None if guard is None else guard.before_forward)
        finally:
            torch.set_default_dtype(previous_dtype)
        committed = expand_motion(rollout['committed'])
        prediction_history = expand_motion(rollout['prefix_history'][0]['gt'][:, :20]) if mode == 'self_history' else None
        target = synthetic_target(60 if mode == 'cold_start' else 40, 0 if mode == 'cold_start' else 30)
        objectives = compute_rollout_objectives(
            committed, target, unit_kind=mode, dt=1 / 15,
            mean_axis_angle=torch.zeros(141), std_axis_angle=torch.ones(141),
            face_mean=torch.zeros(51), face_std=torch.ones(51), amplitude_block_frames=10,
            prediction_history=prediction_history,
            target_history=synthetic_target(20, 10) if mode == 'self_history' else None)
        observations = {'committed': committed, 'entry_history':
                        torch.empty(0, dtype=torch.float64) if prediction_history is None else prediction_history}
        return {'losses': objectives['losses'], 'metadata': {
            'mode': mode, 'seed': seed, 'sampler_counts': rollout['counts'],
            'original_forward_calls_outside_rollout_guard': 1,
            'full_rk4_steps': 50, 'activity_windows': 4, 'warmup_requires_grad':
            None if rollout['warmup_output'] is None else rollout['warmup_output'].requires_grad,
            'endpoint_definition': objectives['definition'], 'supports': objectives['support']},
            'observations': observations}
    return build


def run_cpu_case(mode, *, seed=144123, guarded=False):
    model = SyntheticCombinationField()
    optimizer = synthetic_adam(model)
    named = tuple(model.named_parameters())
    before = cpu_state_hash(model, optimizer)
    results = {}
    for method in ('combined', 'reference'):
        results[method] = evaluate_two_branch_zero_update(
            model, optimizer, original_loss_builder, make_rollout_builder(mode, seed, guarded=guarded),
            coefficients=dict(ENGINEERING_COEFFICIENTS), seed=seed, method=method)
    comparison = {name: compare_parameter_gradients(named, results['reference']['gradients'][name],
                                                    results['combined']['gradients'][name], rtol=1e-9, atol=1e-8)
                  for name in ('original_total', 'rollout_weighted', 'total')}
    observations_equal = {name: torch.equal(value, results['reference']['observations'][name])
                          for name, value in results['combined']['observations'].items()}
    b1_equal = nested_tensor_hash(results['combined']['post_original_buffers']) == nested_tensor_hash(results['reference']['post_original_buffers'])
    state_equal = before == cpu_state_hash(model, optimizer)
    passed = all(row['matches'] for row in comparison.values()) and all(observations_equal.values()) and b1_equal and state_equal
    report = {'mode': mode, 'matches': passed, 'gradient_comparisons': comparison,
              'observations_bitwise_equal': observations_equal, 'post_original_b1_equal': b1_equal,
              'post_original_bn_changed': results['combined']['report']['b0_sha256'] != results['combined']['report']['b1_sha256'],
              'complete_model_adam_modes_flags_rng_and_grad_restored': state_equal,
              'methods': {method: value['report'] for method, value in results.items()}}
    raw = {method: {component: {name: None if gradient is None else {
        'shape': list(gradient.shape), 'dtype': str(gradient.dtype), 'values': gradient.tolist()}
        for (name, _), gradient in zip(named, gradients)}
        for component, gradients in value['gradients'].items()} for method, value in results.items()}
    return report, raw


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def gpu_draft():
    """Explicit future budget; unresolved scientific/engineering gates stay blocked."""
    return {'schema_version': 1, 'experiment': 'E-160', 'decision': 'D-107',
            'status': 'DRAFT_NOT_EXECUTABLE_NOT_ADMITTED',
            'purpose': 'Zero-update cost/identity check of one engineering gradient combination only',
            'engineering_recipe': {'id': ENGINEERING_RECIPE_ID, 'original_total_coefficient': 1.,
                                   'endpoint_coefficients': dict(ENGINEERING_COEFFICIENTS),
                                   'training_lambda_selected': False, 'scientific_quality_claim': False},
            'case_ids': ['2_scott_0_26_26/144123/cold_start', '2_scott_0_26_26/144123/self_history'],
            'case_choice': 'Protocol position fixed before observing combination results; two cases serial',
            'checkpoint_sha256': '7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9',
            'adam_step_required': 1510, 'cfm_batch': 4, 'epoch': 10,
            'changed_entrypoint_bindings': {name: sha(ROOT / name) for name in
                                           ('runner.py', 'trainers/ddpm_beat_trainer.py',
                                            'datasets/beat.py', 'utils/evaluation_runtime.py')},
            'source_binding_status': 'E159 changes dataset/trainer/runner and adds eval helper; freshly bind final sources before any GPU protocol',
            'branch_lifecycle': ['train original_total VJP; record B1; release original graph',
                                 'restore B0; eval full RK4/50 weighted rollout VJP; release rollout graph',
                                 'sum detached gradients by parameter name; no clipping or optimizer step',
                                 'restore B0/model/complete Adam/modes/flags/RNG/.grad'],
            'budget': {'per_case_wall_seconds': 1800, 'aggregate_wall_seconds': 3600,
                       'host_rss_bytes': 32 << 30, 'cuda_allocated_bytes': 32 << 30,
                       'cpu_gradient_storage_bytes': 8 << 30, 'minimum_free_cuda_bytes': 34 << 30,
                       'case_parallelism': 1, 'optimizer_updates': 0, 'automatic_retries': 0},
            'network_call_design': {'ordinary_parity_calls': {'cold_start': 800, 'self_history': 1000},
                                    'combined_checkpoint_forward_and_vjp_hypothesis': {'cold_start': 1600, 'self_history': 1800},
                                    'proposed_combined_only_field_cap': {'cold_start': 2400, 'self_history': 2800},
                                    'cfm_forward_calls_outside_field_cap_per_case': 1,
                                    'cfm_parameter_vjps_per_case': 1, 'weighted_rollout_vjps_per_case': 1,
                                    'reference_eight_vjps_included': False,
                                    'actual_real_model_call_counts_verified': False},
            'admission_blockers': ['No CUDA-capable isolated runner/parent watchdog/source binding has been prepared',
                                   'CPU toy gradients do not certify actual E9 raw gradients',
                                   'GPU numerical tolerances and gradient-validation mode must be frozen before output',
                                   'Old E154/E158 archives contain no raw parameter-gradient reference',
                                   'If fresh eight-VJP transient reference is required, separately budget it; do not silently add it',
                                   'Engineering coefficients are not a training recipe; scientific lambda/frequency/protection gates unresolved'],
            'stopping': ['Any identity, state, finite-value, topology, numeric or budget failure stops the recipe',
                         'Do not reduce RK4/50, detach history, alter batch, retry, or extend time automatically'],
            'quality_admission': 'NOT_EVALUATED', 'training_authorized': False, 'gpu_execution_authorized_by_this_file': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='New empty CPU-only evidence directory; existing path is rejected')
    args = parser.parse_args(argv)
    out = args.out.resolve()
    if out == ROOT or ROOT not in out.parents:
        raise ValueError('CPU evidence directory must be a new child of the repository')
    out.mkdir(parents=True, exist_ok=False)
    protocol = {'schema_version': 1, 'experiment': 'E-160', 'decision': 'D-107',
                'status': 'CPU_ENGINEERING_PROTOCOL_FROZEN_BEFORE_EXECUTION',
                'recipe_id': ENGINEERING_RECIPE_ID, 'coefficients': dict(ENGINEERING_COEFFICIENTS),
                'recipe_scope': 'Fixed arithmetic fixture only; no scientific training lambda was chosen',
                'device': 'cpu', 'synthetic_only': True, 'model_channels': 2,
                'physical_objective_channels': 192, 'dtype': 'torch.float64',
                'sampler_default_dtype_scope': 'float64 synthetic forward construction only; caller default restored before VJP',
                'methods': ['combined', 'reference'], 'modes': ['cold_start', 'self_history'], 'seed': 144123,
                'rk4_steps_per_window': 50, 'gradient_windows': 4, 'full_history_gradient': True,
                'original_loss': 'Synthetic train BN/dropout scalar, not research trainer final_loss',
                'reference': 'Fresh eight separate endpoint VJPs plus one original VJP on synthetic graphs',
                'rtol': 1e-9, 'atol': 1e-8, 'bn_dropout_probability': .35,
                'state_restoration': ['parameters', 'buffers/B0', 'complete manually populated toy Adam',
                                      'mixed module modes', 'branch flags', 'Python/NumPy/Torch CPU RNG', 'absent .grad'],
                'budget': {'cpu_threads': 1, 'per_rollout_branch_seconds': 600, 'host_rss_bytes': 4 << 30,
                           'cpu_snapshot_bytes': 64 << 20, 'optimizer_updates': 0},
                'runtime_sha256': {name: sha(ROOT / name) for name in RUNTIME_DEPENDENCIES},
                'public_dependency_sha256': {name: sha(ROOT / name) for name in PUBLIC_DEPENDENCIES},
                'research_checkpoint_loaded': False, 'data_loaded': False, 'cuda_initialized': False,
                'training_lambda_selected': False, 'quality_admission': 'NOT_EVALUATED', 'training_authorized': False}
    write_json(out / 'protocol.json', protocol)
    write_json(out / 'gpu_cost_protocol_draft.json', gpu_draft())
    original = json.loads((ROOT / (PRIOR + 'rollout_stage0_v1/protocol.json')).read_text(encoding='utf-8'))
    old_sources = {name: {'prior_sha256': digest, 'current_sha256': sha(ROOT / name)}
                   for name, digest in original['source_sha256'].items()}
    changed = [name for name, item in old_sources.items() if item['prior_sha256'] != item['current_sha256']]
    expected_changes = {'runner.py', 'trainers/ddpm_beat_trainer.py', 'datasets/beat.py'}
    write_json(out / 'prior_frozen_source_verification.json', {
        'files': old_sources, 'count': len(old_sources), 'changed': changed,
        'all_legacy_sources_match': not changed,
        'known_E159_entrypoint_changes': sorted(expected_changes),
        'reuse_legacy_frozen_payload_admitted': False,
        'note': 'Legacy archives are preserved; current E159 entrypoints require fresh GPU source binding.'})
    if set(changed) - expected_changes:
        raise RuntimeError('Unexpected change beyond E159 entrypoints; no CPU model execution')
    torch.set_num_threads(1)
    started = time.monotonic()
    reports, raw = [], {}
    try:
        for mode in protocol['modes']:
            report, gradients = run_cpu_case(mode, seed=protocol['seed'], guarded=True)
            reports.append(report); raw[mode] = gradients
            if not report['matches']:
                raise RuntimeError('CPU raw-parameter equivalence failed: ' + mode)
        summary = {'schema_version': 1, 'status': 'PASS_CPU_SYNTHETIC_COMBINATION_ONLY',
                   'protocol_sha256': sha(out / 'protocol.json'), 'cases': reports,
                   'elapsed_seconds': time.monotonic() - started, 'optimizer_updates': 0,
                   'cuda_initialized': torch.cuda.is_initialized(), 'research_checkpoint_loaded': False,
                   'training_lambda_selected': False, 'quality_admission': 'NOT_EVALUATED',
                   'training_authorized': False, 'python': platform.python_version(), 'torch': torch.__version__,
                   'limitations': ['Tiny two-channel synthetic field, not real E9 CUDA equivalence or training throughput',
                                   'The production eight physical losses are applied to a synthetic 192-channel expansion',
                                   'Two branch VJPs, not one shared backward; no clip, step, candidate weight or quality evaluation',
                                   'Toy Adam tensors are manually populated fixtures, not evidence of 1510 toy updates']}
        write_json(out / 'raw_synthetic_gradients.json', raw)
        write_json(out / 'summary.json', summary)
        manifest = {path.name: sha(path) for path in out.iterdir() if path.is_file()}
        write_json(out / 'manifest.json', {'files_sha256': manifest, 'protocol_sha256': sha(out / 'protocol.json')})
        print(json.dumps({'status': summary['status'], 'directory': str(out), 'elapsed_seconds': summary['elapsed_seconds'],
                          'protocol_sha256': summary['protocol_sha256'], 'optimizer_updates': 0, 'cuda_initialized': summary['cuda_initialized']}))
    except Exception as error:
        write_json(out / 'failure.json', {'status': 'CPU_FAIL_STOP', 'error_type': type(error).__name__,
                                         'error': str(error), 'partial_cases': reports, 'optimizer_updates': 0})
        raise


if __name__ == '__main__':
    main()
