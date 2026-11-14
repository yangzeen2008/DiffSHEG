"""Versioned repeat parent loader: original model/checkpoint checks preserved.

Only routing ownership changes. Import loads no model, tensor or optimizer.
"""
import json
from pathlib import Path
from utils.c010_es_bound_inputs import ROOT,CONFIG,checked_bytes,stream_verify
from utils.c010_es_owned_process import require
from utils.c010_owned_dataset_route_v1 import OwnedDatasetRoute

_ROUTE=OwnedDatasetRoute()


def load_original_parents(plan,*,check_budget):
    with _ROUTE.loading():
        return _load_pair(plan,check_budget=check_budget)


def _load_pair(plan, *, check_budget):
    """Future GPU worker only. No sampling/update; rehash checkpoint after load."""
    import copy
    import types
    check_budget()
    source = next(b for b in plan['source_bindings'] if b['path'].endswith('runtime_protocol_v1.json'))
    history = json.loads(checked_bytes(source, cap=1 << 20, check_budget=check_budget))
    config_b = next(b for b in history['input_bindings'] if Path(b['path']).resolve() == CONFIG.resolve())
    cfg = json.loads(checked_bytes(config_b, cap=1 << 20, check_budget=check_budget))
    require(cfg['PE'] == 'pe_sinu' and cfg['n_poses'] == 34 and cfg['audio_dim'] == 128
            and cfg['style_dim'] == 30, 'Original condition/configuration convention')
    checkpoint = ROOT/plan['common']['parent']['checkpoint']
    expected = dict(path=str(checkpoint), bytes=checkpoint.stat().st_size,
                    sha256=plan['common']['parent']['expected_checkpoint_sha256_from_archive'])
    stream_verify(expected, check_budget=check_budget)
    import torch
    require(torch.cuda.is_available(), 'Original CUDA worker required')
    torch.set_num_threads(4); torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    _ROUTE.route()
    from models.transformer import UniDiffuser
    from utils.c010_arm_dual_executor import ArmDualTrajectoryExecutor
    from assets.measure_c010_e095_fixed_risk_v1 import model_hash
    opt = types.SimpleNamespace(**cfg); opt.device = torch.device('cuda:0')
    reference = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
        num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
        no_eff=opt.no_eff, pe_type=opt.PE)
    saved = torch.load(str(checkpoint), map_location='cpu', mmap=True, weights_only=False)
    reference.load_state_dict(saved['encoder'], strict=True); del saved
    candidate = copy.deepcopy(reference)
    reference.to(opt.device); candidate.to(opt.device)
    executor = ArmDualTrajectoryExecutor(reference, candidate)
    expected_state = plan['common']['parent']['expected_model_state_sha256_from_archive']
    require(model_hash(reference) == model_hash(candidate) == expected_state, 'Exact separate E9 parent states')
    stream_verify(expected, check_budget=check_budget)
    check_budget()
    _ROUTE.seal()
    return executor
