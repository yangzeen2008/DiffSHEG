"""Shared, explicit audio conditions for the legacy BEAT window contract.

Full windows reproduce training's per-crop Mel and HuBERT operations; bitwise
agreement with caches also depends on the producing environment. Padding
an incomplete deployment window is a new, declared boundary rule; it is not
claimed equivalent to the historical full-audio deployment entry point. This
module never downloads models or silently opts into timestamp-based features.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import metadata
from numbers import Integral
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F


AUDIO_CONDITIONING_VERSION = 1


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _waveform(audio):
    if torch.is_tensor(audio):
        if audio.requires_grad:
            raise ValueError("Raw audio conditioning does not accept a gradient-bearing waveform")
        audio = audio.detach().cpu().numpy()
    array = np.asarray(audio)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("Audio must be nonempty mono samples")
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError("Audio samples must have floating dtype; integer PCM needs explicit scaling")
    if not np.isfinite(array).all():
        raise ValueError("Audio samples must be finite")
    return array


def load_audio_16k(path, target_sr=16000):
    """Use the training preprocessor's decoder/channel/dtype semantics.

    SoundFile decodes to float64, stereo takes channel zero, resampling precedes
    the final float32 cast. target_sr remains configurable for the historical
    preprocessing API; legacy_windowed callers must use its default 16000.
    """
    import librosa
    import soundfile as sf

    target_sr = _positive_int(target_sr, "target_sr")
    audio, sample_rate = sf.read(path, dtype="float64")
    if audio.ndim == 2:
        audio = audio[:, 0]
    audio = _waveform(audio)
    if sample_rate != target_sr:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=target_sr,
                                 res_type="soxr_hq", fix=True, scale=False, axis=-1)
    audio = audio.astype(np.float32)
    return _waveform(audio)


@dataclass(frozen=True)
class AudioConditioningSpec:
    profile: str = "legacy_windowed"
    version: int = AUDIO_CONDITIONING_VERSION
    sample_rate: int = 16000
    pose_fps: int = 15
    pose_frames: int = 34
    context: str = "independent_motion_window"
    feature_timebase: str = "legacy_endpoint_resize_align_corners_true"

    @property
    def window_samples(self):
        return self.pose_frames * self.sample_rate // self.pose_fps

    def to_metadata(self, component_identity: Optional[Mapping[str, Any]] = None):
        versions = {}
        for package in ("numpy", "torch", "librosa", "soxr", "soundfile", "transformers"):
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = None
        return {
            **asdict(self),
            "window_samples": self.window_samples,
            "audio_start_rule": "floor(source_frame * sample_rate / pose_fps)",
            "decoder": {"library": "soundfile", "decoded_dtype": "float64",
                        "stereo": "channel_0", "resample_before_cast": True,
                        "output_dtype": "float32", "target_sr": 16000},
            "default_tail_padding": "zero",
            "resample": {"orig_sr": 16000, "target_sr": 18000,
                         "res_type": "soxr_hq", "fix": True, "scale": False, "axis": -1},
            "mel": {"sample_rate": 18000, "n_fft": 2048, "hop_length": 1200,
                    "win_length": None, "window": "hann", "center": True,
                    "pad_mode": "constant", "power": 2.0, "n_mels": 128,
                    "fmin": 0.0, "fmax": None, "htk": False,
                    "norm": "slaney", "filter_dtype": "float32"},
            "processor_scope": "normalize_each_waveform_crop_independently",
            "hubert_resize": {"mode": "linear", "align_corners": True},
            "libraries": versions,
            "component_identity": dict(component_identity or {}),
            "identity_verified_by_this_module": False,
            "compatibility": "Full windows only; tail padding is explicit new context, and old full-audio deployment is a different protocol.",
        }


LEGACY_WINDOWED_SPEC = AudioConditioningSpec()


def get_audio_conditioning_spec(profile="legacy_windowed"):
    if profile != LEGACY_WINDOWED_SPEC.profile:
        raise ValueError(f"Unsupported audio conditioning profile: {profile!r}; fixed-context/timestamp profiles are not implemented")
    return LEGACY_WINDOWED_SPEC


def _legacy_spec(spec):
    if spec != LEGACY_WINDOWED_SPEC:
        raise ValueError("Window builder currently supports only the fixed 34-frame legacy_windowed spec")
    return spec


@dataclass(frozen=True)
class AudioWindow:
    samples: np.ndarray
    source_frame: int
    start_sample: int
    valid_samples: int
    valid_frames: int
    right_padding_samples: int
    tail_padding: str

    def to_metadata(self):
        return {"source_frame": self.source_frame, "start_sample": self.start_sample,
                "valid_samples": self.valid_samples, "valid_frames": self.valid_frames,
                "right_padding_samples": self.right_padding_samples,
                "tail_padding": self.tail_padding,
                "full_window": self.right_padding_samples == 0}


def crop_audio_window(audio, source_frame, *, spec=LEGACY_WINDOWED_SPEC, tail_padding="zero"):
    """Crop on the source-frame clock; declare every synthetic tail sample.

    valid_frames follows the existing custom-audio output-duration convention:
    max(1, floor(audio_samples * 15 / 16000)), minus the source frame. A crop
    beyond that range may have valid_frames=0; the sequence builder rejects it.
    Integer arithmetic avoids accumulating rounded per-window audio strides.
    """
    spec = _legacy_spec(spec)
    wave = _waveform(audio)
    if isinstance(source_frame, bool) or not isinstance(source_frame, Integral) or source_frame < 0:
        raise ValueError("source_frame must be a nonnegative integer")
    if tail_padding not in ("zero", "edge", "error"):
        raise ValueError("tail_padding must be zero, edge or error")
    source_frame = int(source_frame)
    start = source_frame * spec.sample_rate // spec.pose_fps
    samples = wave[start:start + spec.window_samples].copy()
    valid_samples = samples.size
    padding = spec.window_samples - valid_samples
    if padding:
        if tail_padding == "error":
            raise ValueError("Incomplete audio window requires an explicit padding policy")
        if tail_padding == "edge":
            if not valid_samples:
                raise ValueError("Cannot edge-pad a crop with no source samples")
            samples = np.pad(samples, (0, padding), mode="edge")
        else:
            samples = np.pad(samples, (0, padding), mode="constant")
    total_frames = max(1, wave.size * spec.pose_fps // spec.sample_rate)
    valid_frames = min(spec.pose_frames, max(0, total_frames - source_frame))
    return AudioWindow(samples, source_frame, start, int(valid_samples), int(valid_frames),
                       int(padding), tail_padding)


def legacy_mel(audio, pose_frames=34):
    """Reproduce training Mel numerics; supports long/test or 150-frame inputs."""
    import librosa

    wave = _waveform(audio)
    pose_frames = _positive_int(pose_frames, "pose_frames")
    resampled = librosa.resample(wave, orig_sr=16000, target_sr=18000,
                                res_type="soxr_hq", fix=True, scale=False, axis=-1)
    mel = librosa.feature.melspectrogram(
        y=resampled, sr=18000, n_fft=2048, hop_length=1200, win_length=None,
        window="hann", center=True, pad_mode="constant", power=2.0,
        n_mels=128, fmin=0.0, fmax=None, htk=False, norm="slaney", dtype=np.float32,
    )
    if mel.shape[-1] < pose_frames:
        raise ValueError("Audio is too short for requested Mel frames; crop/pad explicitly first")
    result = np.swapaxes(mel[..., :pose_frames], -1, -2)
    if not np.isfinite(result).all():
        raise ValueError("Mel extraction produced nonfinite values")
    return result


@torch.no_grad()
def extract_hubert_batch(audio_batch, processor, model, device="cpu"):
    """Match legacy cache extraction, retaining only each waveform's tokens.

    Callers provide loaded, evaluation-mode components. No weights or mode are
    changed. This function does not resize to the motion frame count.
    """
    if processor is None or model is None:
        raise ValueError("HuBERT extraction needs both processor and model")
    if getattr(model, "training", False):
        raise ValueError("HuBERT must be in evaluation mode")
    waves = [_waveform(wave).astype(np.float32, copy=False) for wave in audio_batch]
    if not waves:
        raise ValueError("HuBERT batch must not be empty")
    if any(len(wave) < 400 for wave in waves):
        raise ValueError("HuBERT crops need at least 400 samples; pad explicitly first")
    processed = processor(waves, return_tensors="pt", sampling_rate=16000, padding=True)
    model_inputs = {key: value.to(device) for key, value in processed.items()
                    if key in ("input_values", "attention_mask")}
    hidden = model(**model_inputs).last_hidden_state
    if hidden.ndim != 3 or hidden.shape[0] != len(waves) or not torch.isfinite(hidden).all():
        raise ValueError("HuBERT returned invalid batch features")
    hidden = hidden.detach().cpu().numpy()
    features = []
    for row, wave in zip(hidden, waves):
        feature_length = int(model._get_feat_extract_output_lengths(torch.tensor(len(wave))).item())
        if not 0 < feature_length <= row.shape[0]:
            raise ValueError("HuBERT token count is inconsistent with waveform length")
        features.append(row[:feature_length].astype(np.float32, copy=False))
    return features


def resize_hubert_tokens(features, pose_frames):
    """Legacy endpoint interpolation, preserving Tensor dtype/device/gradient."""
    pose_frames = _positive_int(pose_frames, "pose_frames")
    tensor = features if torch.is_tensor(features) else torch.as_tensor(features)
    if tensor.ndim != 2 or not all(tensor.shape) or not tensor.is_floating_point():
        raise ValueError("HuBERT features must be a nonempty floating [tokens, channels] tensor")
    if not torch.isfinite(tensor).all():
        raise ValueError("HuBERT features must be finite")
    return F.interpolate(tensor.swapaxes(-1, -2).unsqueeze(0), size=pose_frames,
                         mode="linear", align_corners=True).swapaxes(-1, -2).squeeze(0)


def build_legacy_windowed_conditions(audio, source_frames: Sequence[int], processor=None,
                                     model=None, device="cpu", *, batch_size=8,
                                     tail_padding="zero", spec=LEGACY_WINDOWED_SPEC,
                                     component_identity: Optional[Mapping[str, Any]] = None):
    """Return CPU conditions in source_frames order, plus explicit provenance.

    Pass neither processor nor model for Mel-only operation. HuBERT batching
    changes throughput, not crop boundaries or processor normalization support.
    """
    spec = _legacy_spec(spec)
    batch_size = _positive_int(batch_size, "batch_size")
    if (processor is None) != (model is None):
        raise ValueError("Supply both HuBERT components or neither")
    wave = _waveform(audio)
    frames = list(source_frames)
    if not frames:
        raise ValueError("At least one source frame is required")
    windows = [crop_audio_window(wave, start, spec=spec, tail_padding=tail_padding) for start in frames]
    if any(window.valid_frames == 0 for window in windows):
        raise ValueError("Requested window starts outside the real motion timeline")
    mel = np.stack([legacy_mel(window.samples, spec.pose_frames) for window in windows])
    hubert = None
    if model is not None:
        raw_features = []
        for start in range(0, len(windows), batch_size):
            raw_features.extend(extract_hubert_batch(
                [window.samples for window in windows[start:start + batch_size]], processor, model, device))
        hubert = torch.stack([resize_hubert_tokens(feature, spec.pose_frames) for feature in raw_features])
    return {"mel": mel, "hubert": hubert, "windows": [window.to_metadata() for window in windows],
            "spec": spec.to_metadata(component_identity)}
