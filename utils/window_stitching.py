"""Utilities for continuity-safe long-form and cached-window inference."""

from __future__ import annotations

import math

import torch


def inference_window_starts(frame_count, size, step, lookahead_frames=0):
    """Cover every real frame with committed output, never with lookahead."""
    if frame_count <= 0 or size <= 0 or step <= 0:
        raise ValueError('frame_count, size and step must be positive')
    if not 0 <= lookahead_frames < size or step > size - lookahead_frames:
        raise ValueError('invalid inference window/lookahead/step contract')
    committed_span = size - lookahead_frames
    extra = max(0, frame_count - committed_span)
    count = 1 + (extra + step - 1) // step
    return [index * step for index in range(count)]


def make_inference_windows(values, size, step, lookahead_frames=0):
    """Use fixed-size windows with replicated right context at the audio end.

    Padding is context only; callers trim stitched output to the real length.
    Dictionary modalities must already share the same frame timeline.
    """
    if isinstance(values, dict):
        if not values:
            return []
        lengths = {value.shape[1] for value in values.values()}
        if len(lengths) != 1:
            raise ValueError('condition modalities must have matching lengths')
        windows = {key: make_inference_windows(value, size, step, lookahead_frames)
                   for key, value in values.items()}
        return [{key: items[index] for key, items in windows.items()}
                for index in range(len(next(iter(windows.values()))))]
    starts = inference_window_starts(values.shape[1], size, step, lookahead_frames)
    windows = []
    for start in starts:
        window = values[:, start:start + size]
        if window.shape[1] < size:
            repeat = [1] * values.ndim
            repeat[1] = size - window.shape[1]
            window = torch.cat((window, window[:, -1:].repeat(*repeat)), dim=1)
        windows.append(window)
    return windows


def inference_commit_end(size, step, lookahead_frames, *, final):
    """Deferred overlap stitching: the last window releases no right lookahead."""
    return size - lookahead_frames if final else step


def resolve_overlap_len(
    n_poses,
    stride,
    overlap_len,
    *,
    auto_overlap,
    sequential,
    lookahead_frames=0,
):
    """Resolve a safe overlap while preserving explicit non-sequential tests."""
    overlap = int(overlap_len)
    lookahead = int(lookahead_frames)
    if lookahead < 0:
        raise ValueError("lookahead_frames must be non-negative")
    if sequential and auto_overlap and overlap <= 0:
        overlap = int(n_poses) - int(stride) - lookahead
    if overlap < 0 or overlap >= int(n_poses):
        raise ValueError(
            f"overlap_len must satisfy 0 <= overlap_len < n_poses; "
            f"got overlap_len={overlap}, n_poses={n_poses}"
        )
    return overlap


def audio_windows_are_consecutive(
    previous,
    current,
    *,
    pose_stride,
    pose_fps,
    audio_fps,
    atol=1e-7,
):
    """Return True only when two fixed windows share the expected raw audio."""
    if previous is None or current is None:
        return False
    previous = previous.reshape(-1)
    current = current.reshape(-1)
    if previous.numel() != current.numel():
        return False

    exact_step = float(pose_stride) * float(audio_fps) / float(pose_fps)
    candidate_steps = {int(math.floor(exact_step)), int(math.ceil(exact_step))}
    for step_samples in candidate_steps:
        overlap_samples = previous.numel() - step_samples
        if overlap_samples <= 0:
            continue
        if torch.allclose(
            previous[-overlap_samples:],
            current[:overlap_samples],
            rtol=0.0,
            atol=atol,
        ):
            return True
    return False


def make_prefix_inpaint(
    template,
    previous_output,
    overlap_len,
    *,
    lookahead_frames=0,
):
    """Reuse the committed portion of the prior window as the next prefix.

    With right lookahead, the final frames are deliberately uncommitted.  The
    next prefix therefore ends before them instead of copying the raw tail.
    """
    if previous_output is None or overlap_len <= 0:
        return {}
    if template.shape[0] != previous_output.shape[0]:
        raise ValueError("template and previous_output batch sizes must match")
    if template.shape[-1] != previous_output.shape[-1]:
        raise ValueError("template and previous_output feature sizes must match")
    lookahead = int(lookahead_frames)
    if lookahead < 0:
        raise ValueError("lookahead_frames must be non-negative")
    overlap = min(int(overlap_len), template.shape[1], previous_output.shape[1])
    source_end = previous_output.shape[1] - lookahead
    source_start = source_end - overlap
    if source_start < 0 or source_end > previous_output.shape[1]:
        raise ValueError("previous output is too short for overlap and lookahead")
    known = torch.zeros_like(template)
    mask = torch.zeros_like(template, dtype=torch.bool, device=template.device)
    known[:, :overlap] = previous_output[:, source_start:source_end].to(template)
    mask[:, :overlap] = True
    return {"gt": known, "outpainting_mask": mask}
