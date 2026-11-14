"""Custom-audio preflight with statistics only: never open a test dataset."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from utils.cache_versions import MOTION_STD_FLOOR
from utils.rotation_contract import validate_axis_angle_stats


def load_custom_audio_statistics(opt):
    """Load the same verified de-normalization arrays used by the BEAT dataset."""
    root = Path(opt.mean_pose_path)
    opt.axis_angle_stats_id = validate_axis_angle_stats(root)
    values = SimpleNamespace()
    for attribute, relative in (
        ('mean_pose', f'{opt.pose_rep}/bvh_mean.npy'),
        ('std_pose', f'{opt.pose_rep}/bvh_std.npy'),
        ('mean_pose_axis_angle', 'axis_angle_mean.npy'),
        ('std_pose_axis_angle', 'axis_angle_std.npy'),
    ):
        array = np.load(root / relative, allow_pickle=False)
        if array.shape != (141,) or not np.isfinite(array).all():
            raise ValueError('Custom audio requires finite 141-channel BEAT statistics')
        if attribute.startswith('std_') and (array < 0).any():
            raise ValueError('Negative motion standard deviation')
        setattr(values, attribute, array)
    if (values.std_pose <= 0).any():
        raise ValueError('Euler output standard deviation must be positive')
    values.axis_angle_std_for_cache = np.maximum(values.std_pose_axis_angle, MOTION_STD_FLOOR)
    return values


def validate_custom_audio_request(opt, checkpoint_path):
    """Fail before neural-network loading when a conditioning identity is absent."""
    from utils.audio_conditioning import get_audio_conditioning_spec
    from utils.deployment_contract import (
        audio_protocol_from_local_directory, load_legacy_deployment_sidecar,
        validate_deployment_contract,
    )

    if not getattr(opt, 'deployment_contract', None):
        raise ValueError('Custom audio requires --deployment_contract: bind this checkpoint '
                         'to verified statistics, local HuBERT and speaker evidence first')
    if not getattr(opt, 'custom_speaker_ids', None):
        raise ValueError('Specify --custom_speaker_ids covered by the checkpoint contract')
    if not getattr(opt, 'custom_hubert_path', None):
        raise ValueError('Specify the hash-bound local snapshot with --custom_hubert_path')
    if (opt.n_poses != 34 or getattr(opt, 'use_aud_feat', None)
            or getattr(opt, 'use_single_style', False)):
        raise ValueError('The new custom-audio contract supports 34-frame Mel conditions '
                         'and explicit speaker conditioning only')
    if getattr(opt, 'custom_audio_recipe', None) not in ('legacy_windowed', 'historical_full_clip'):
        raise ValueError('Unsupported custom audio recipe')
    directory = str(Path(opt.custom_hubert_path).resolve())
    template = getattr(opt, 'custom_bvh_template', None)
    if template:
        with Path(template).open(encoding='utf-8') as stream:
            header = [next(stream, '') for _ in range(432)]
        reference = np.fromstring(header[431], sep=' ')
        if (not header[429].startswith('Frames:') or not header[430].startswith('Frame Time:')
                or reference.size != 228 or not np.isfinite(reference).all()):
            raise ValueError('Custom BVH export needs a valid explicit BEAT 228-channel template')
    audio_protocol = audio_protocol_from_local_directory(
        directory, conditioning_spec=get_audio_conditioning_spec().to_metadata(), recipe_id='legacy_windowed',
    )
    binding = load_legacy_deployment_sidecar(checkpoint_path, opt.deployment_contract)
    verified = validate_deployment_contract(
        binding['contract'], stats_directory=Path(opt.mean_pose_path) / opt.facial_rep,
        requested_speaker_ids=opt.custom_speaker_ids, current_audio_protocol=audio_protocol,
        current_axis_angle_stats_id=opt.axis_angle_stats_id,
        checkpoint_sha256=binding['checkpoint_sha256'],
    )
    return {
        'contract_id': verified['contract_sha256'],
        'checkpoint_sha256': verified['checkpoint_sha256'],
        'audio_protocol': verified['audio_protocol'],
        'speaker_ids': list(opt.custom_speaker_ids),
        'hubert_directory': directory,
        'training_audio_recipe': 'legacy_windowed',
        'effective_audio_recipe': opt.custom_audio_recipe,
        'quality_admission': 'NOT_EVALUATED',
    }
