"""CPU contracts for legacy BEAT crop conditions, without downloaded models."""
from types import SimpleNamespace
import json
import math
from pathlib import Path
import tempfile
import unittest

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from utils.audio_conditioning import (
    LEGACY_WINDOWED_SPEC, build_legacy_windowed_conditions, crop_audio_window,
    extract_hubert_batch, get_audio_conditioning_spec, legacy_mel, load_audio_16k,
    resize_hubert_tokens,
)


class MockProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, audio, return_tensors, sampling_rate, padding):
        assert (return_tensors, sampling_rate, padding) == ("pt", 16000, True)
        self.calls.append([wave.copy() for wave in audio])
        width = max(map(len, audio))
        values = np.zeros((len(audio), width), dtype=np.float32)
        mask = np.zeros((len(audio), width), dtype=np.int64)
        for row, wave in enumerate(audio):
            values[row, :len(wave)] = (wave - wave.mean()) / np.sqrt(wave.var() + 1e-7)
            mask[row, :len(wave)] = 1
        return {"input_values": torch.from_numpy(values), "attention_mask": torch.from_numpy(mask),
                "unused_metadata": torch.tensor(99)}


class MockEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.eval()

    def _get_feat_extract_output_lengths(self, length):
        return (length - 400) // 320 + 1

    def forward(self, input_values, attention_mask):
        # Independent crop normalization is observable in these local features;
        # padded tokens are deliberately nonzero to test valid-token trimming.
        windows = input_values.unfold(-1, 400, 320)
        hidden = torch.stack((windows.mean(-1), windows.square().mean(-1)), dim=-1)
        return SimpleNamespace(last_hidden_state=hidden)


def synthetic_audio(samples=90000, dtype=np.float32):
    times = np.arange(samples, dtype=np.float64) / 16000
    return (0.2 * np.sin(2 * np.pi * 220 * times) + 0.04 * np.cos(2 * np.pi * 317 * times)
            + 0.03 * times).astype(dtype)


class AudioConditioningChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_stereo_48k_decoder_matches_preprocessor_channel_and_cast_order(self):
        times = np.arange(48000, dtype=np.float64) / 48000
        left = 0.25 * np.sin(2 * np.pi * 213 * times)
        right = 0.7 * np.cos(2 * np.pi * 701 * times)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stereo.wav"
            sf.write(path, np.stack([left, right], axis=-1), 48000, subtype="PCM_24")
            original, sr = sf.read(path)
            original = original[:, 0]
            original = librosa.resample(original, orig_sr=sr, target_sr=16000).astype(np.float32)
            actual = load_audio_16k(path)
            np.testing.assert_array_equal(actual, original)
            self.assertEqual(actual.dtype, np.float32)
            self.assertEqual(len(actual), 16000)
            # A stereo average is intentionally a different input contract.
            averaged, sr = sf.read(path)
            averaged = librosa.resample(averaged.mean(axis=1), orig_sr=sr, target_sr=16000)
            self.assertGreater(float(np.max(np.abs(actual - averaged))), 0.1)

    def test_mono_decoder_preserves_16k_and_rejects_nonfinite(self):
        wave = synthetic_audio(16000)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mono.wav"
            sf.write(path, wave, 16000, subtype="FLOAT")
            np.testing.assert_array_equal(load_audio_16k(path), wave)
            sf.write(path, np.array([np.nan, 0.2], dtype=np.float32), 16000, subtype="FLOAT")
            with self.assertRaises(ValueError):
                load_audio_16k(path)

    def test_crop_clock_matches_training_without_accumulated_rounding(self):
        wave = synthetic_audio(120000)
        for start in (0, 10, 20, 30, 40, 50, 60):
            crop = crop_audio_window(wave, start, tail_padding="error")
            expected_start = math.floor(start * 16000 / 15)
            self.assertEqual(crop.start_sample, expected_start)
            np.testing.assert_array_equal(crop.samples, wave[expected_start:expected_start + 36266])
            self.assertEqual(crop.valid_frames, 34)
            self.assertEqual(crop.right_padding_samples, 0)
        self.assertEqual(crop_audio_window(wave, 30).start_sample, 32000)
        self.assertNotEqual(crop_audio_window(wave, 30).start_sample, 3 * (10 * 16000 // 15))

    def test_short_and_tail_windows_declare_synthetic_context(self):
        one_sample = crop_audio_window(np.array([0.25], dtype=np.float32), 0)
        self.assertEqual((one_sample.valid_frames, one_sample.valid_samples, one_sample.right_padding_samples), (1, 1, 36265))
        self.assertTrue(np.all(one_sample.samples[1:] == 0))
        wave = synthetic_audio(40000)
        tail = crop_audio_window(wave, 30)
        self.assertEqual((tail.start_sample, tail.valid_samples, tail.valid_frames), (32000, 8000, 7))
        np.testing.assert_array_equal(tail.samples[:8000], wave[32000:])
        self.assertTrue(np.all(tail.samples[8000:] == 0))
        edge = crop_audio_window(wave, 30, tail_padding="edge")
        self.assertTrue(np.all(edge.samples[8000:] == wave[-1]))
        with self.assertRaises(ValueError):
            crop_audio_window(wave, 30, tail_padding="error")
        with self.assertRaises(ValueError):
            build_legacy_windowed_conditions(wave, [37])

    def test_real_librosa_mel_parity_at_training_and_long_frame_counts(self):
        for frames in (34, 150):
            for dtype in (np.float32, np.float64):
                wave = synthetic_audio(frames * 16000 // 15, dtype=dtype)
                original_audio = librosa.resample(wave, orig_sr=16000, target_sr=18000)
                original = librosa.feature.melspectrogram(y=original_audio, sr=18000,
                                                          hop_length=1200, n_mels=128)
                original = original[..., :frames].swapaxes(-1, -2)
                np.testing.assert_array_equal(legacy_mel(wave, frames), original)

    def test_hubert_matches_original_batch_extraction_and_trims_padding(self):
        waves = [synthetic_audio(36266), synthetic_audio(19000)]
        processor, model = MockProcessor(), MockEncoder()
        actual = extract_hubert_batch(waves, processor, model)
        processed = MockProcessor()(waves, return_tensors="pt", sampling_rate=16000, padding=True)
        inputs = {k: v for k, v in processed.items() if k in ("input_values", "attention_mask")}
        expected = model(**inputs).last_hidden_state.numpy()
        for row, result, wave in zip(expected, actual, waves):
            length = int(model._get_feat_extract_output_lengths(torch.tensor(len(wave))))
            np.testing.assert_array_equal(result, row[:length].astype(np.float32))
        self.assertEqual([len(x) for x in actual], [113, 59])

    def test_resize_parity_dtype_gradient_and_single_dimensions(self):
        for frames in (1, 34, 150):
            source = torch.arange(113 * 4, dtype=torch.float64).reshape(113, 4).requires_grad_()
            actual = resize_hubert_tokens(source, frames)
            original = F.interpolate(source.T.unsqueeze(0), size=frames, mode="linear",
                                     align_corners=True).transpose(-1, -2).squeeze(0)
            self.assertTrue(torch.equal(actual, original))
            self.assertEqual(actual.dtype, source.dtype)
            self.assertEqual(actual.device, source.device)
            actual.sum().backward()
            self.assertTrue(torch.isfinite(source.grad).all())
        self.assertEqual(tuple(resize_hubert_tokens(torch.ones(1, 1), 1).shape), (1, 1))

    def test_builder_batching_order_and_mel_only(self):
        wave = synthetic_audio()
        starts = [20, 0, 10]
        one = build_legacy_windowed_conditions(wave, starts, MockProcessor(), MockEncoder(), batch_size=1)
        batch = build_legacy_windowed_conditions(wave, starts, MockProcessor(), MockEncoder(), batch_size=3)
        np.testing.assert_array_equal(one["mel"], batch["mel"])
        self.assertTrue(torch.equal(one["hubert"], batch["hubert"]))
        self.assertEqual([w["source_frame"] for w in batch["windows"]], starts)
        mel_only = build_legacy_windowed_conditions(wave, starts)
        self.assertIsNone(mel_only["hubert"])
        np.testing.assert_array_equal(mel_only["mel"], batch["mel"])
        for row, start in enumerate(starts):
            crop = crop_audio_window(wave, start)
            expected = resize_hubert_tokens(extract_hubert_batch([crop.samples], MockProcessor(), MockEncoder())[0], 34)
            self.assertTrue(torch.equal(expected, batch["hubert"][row]))

    def test_real_cache_wrapper_and_custom_builder_receive_same_crop_conditions(self):
        # Exercise the production cache wrapper, not a test copy of its body.
        import build_hubert_cache

        wave = synthetic_audio()
        starts = [0, 10, 20]
        crops = [crop_audio_window(wave, start, tail_padding="error").samples for start in starts]
        cached_tokens = build_hubert_cache._extract_batch(crops, MockProcessor(), MockEncoder(), "cpu")
        custom = build_legacy_windowed_conditions(wave, starts, MockProcessor(), MockEncoder(), "cpu")
        for row, (crop, tokens) in enumerate(zip(crops, cached_tokens)):
            expected_features = resize_hubert_tokens(torch.from_numpy(tokens).float(), 34)
            self.assertTrue(torch.equal(expected_features, custom["hubert"][row]))
            np.testing.assert_array_equal(legacy_mel(crop, 34), custom["mel"][row])
            self.assertTrue(custom["windows"][row]["full_window"])

    def test_profile_metadata_and_unimplemented_paths_reject(self):
        spec = get_audio_conditioning_spec()
        self.assertEqual(spec, LEGACY_WINDOWED_SPEC)
        report = spec.to_metadata({"model_sha256": "caller-verified-hash"})
        self.assertEqual(report["resample"]["res_type"], "soxr_hq")
        self.assertEqual(report["component_identity"]["model_sha256"], "caller-verified-hash")
        self.assertFalse(report["identity_verified_by_this_module"])
        self.assertEqual(report["libraries"]["librosa"], librosa.__version__)
        for profile in ("fixed_context", "timestamp_aligned", "legacy_global"):
            with self.assertRaises(ValueError):
                get_audio_conditioning_spec(profile)

    def test_invalid_audio_features_and_components_fail_explicitly(self):
        for wave in (np.array([], dtype=np.float32), np.zeros((2, 16), dtype=np.float32),
                     np.ones(5, dtype=np.int16), np.array([np.nan]), np.array([np.inf])):
            with self.assertRaises(ValueError):
                crop_audio_window(wave, 0)
            with self.assertRaises(ValueError):
                legacy_mel(wave, 1)
        for start in (-1, 0.5, True):
            with self.assertRaises(ValueError):
                crop_audio_window(synthetic_audio(), start)
        with self.assertRaises(ValueError):
            extract_hubert_batch([synthetic_audio(399)], MockProcessor(), MockEncoder())
        with self.assertRaises(ValueError):
            extract_hubert_batch([synthetic_audio()], MockProcessor(), MockEncoder().train())
        with self.assertRaises(ValueError):
            resize_hubert_tokens(torch.tensor([[float("nan")]]), 34)
        with self.assertRaises(ValueError):
            build_legacy_windowed_conditions(synthetic_audio(), [0], MockProcessor(), None)


class FacialCacheIdentityChecks(unittest.TestCase):
    @staticmethod
    def dataset():
        from datasets.beat import BeatDataset
        item = BeatDataset.__new__(BeatDataset)
        item.opt = SimpleNamespace(mode="train", adopt_motion_cache=False, allow_legacy_motion_cache=False)
        item.n_samples = 1
        item.axis_angle_stats_id = "axis-identity"
        item.facial_stats_id = "face-identity"
        item.temporal_manifest = {"manifest_id": "timeline-identity"}
        item.temporal_alignment_valid = True
        item.loader_type = "train"
        item.pose_length = item.ori_length = 34
        item.ori_stride = 10
        item.audio_fps, item.pose_fps = 16000, 15
        item.pose_rep = "bvh_rot"
        item.motion_cache_id = None
        item.hubert_manifest = None
        return item

    def test_new_facial_manifest_binds_but_legacy_missing_id_stays_unverified(self):
        from utils.cache_versions import MOTION_MANIFEST_NAME
        item = self.dataset()
        payload = item._motion_manifest_payload(1)
        self.assertEqual(payload["facial_stats_id"], "face-identity")
        payload["cache_id"] = "original-cache-id"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / MOTION_MANIFEST_NAME
            path.write_text(json.dumps(payload), encoding="utf-8")
            item._validate_motion_manifest(directory)
            self.assertTrue(item.facial_cache_identity_bound)
            payload.pop("facial_stats_id")
            saved = json.dumps(payload)
            path.write_text(saved, encoding="utf-8")
            item._validate_motion_manifest(directory)
            item._record_cache_contract()
            self.assertFalse(item.facial_cache_identity_bound)
            self.assertFalse(item.opt.facial_cache_identity_bound)
            self.assertEqual(item.opt.facial_stats_id, "face-identity")
            self.assertEqual(item.opt.audio_conditioning_spec["pose_frames"], 34)
            self.assertEqual(path.read_text(encoding="utf-8"), saved)

    def test_declared_wrong_or_empty_facial_id_cannot_use_adopt_or_legacy_flags(self):
        from utils.cache_versions import MOTION_MANIFEST_NAME
        item = self.dataset()
        payload = item._motion_manifest_payload(1)
        payload["cache_id"] = "original-cache-id"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / MOTION_MANIFEST_NAME
            for wrong in ("other-identity", None, ""):
                payload["facial_stats_id"] = wrong
                saved = json.dumps(payload)
                path.write_text(saved, encoding="utf-8")
                for mode in ("train", "test"):
                    for adopt in (False, True):
                        item.opt = SimpleNamespace(mode=mode, adopt_motion_cache=adopt, allow_legacy_motion_cache=True)
                        with self.assertRaisesRegex(RuntimeError, "Facial cache statistics identity mismatch"):
                            item._validate_motion_manifest(directory)
                        self.assertEqual(path.read_text(encoding="utf-8"), saved)

    def test_later_verified_split_cannot_hide_unbound_train_cache(self):
        item = self.dataset()
        item.facial_cache_identity_bound = False
        item._record_cache_contract()
        item.loader_type = "val"
        item.facial_cache_identity_bound = True
        item._record_cache_contract()
        self.assertFalse(item.opt.facial_cache_identity_bound)
        self.assertFalse(item.opt.facial_cache_bindings["train"]["identity_bound"])
        self.assertTrue(item.opt.facial_cache_bindings["val"]["identity_bound"])


if __name__ == "__main__":
    unittest.main()
