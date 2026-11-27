"""Differentiable batched PyTorch Forward Kinematics for canonical 47-joint BEAT upper body.

Parses the exact parent tree and bone offsets from a canonical BEAT BVH header
(default: Scott rest skeleton) and maps local SO(3) rotation matrices
[B, T, 47, 3, 3] to 3D world-space joint positions [B, T, 47, 3] (in cm).
Intermediate non-canonical bones (e.g. Spine1/2/3, Head) carry identity rotation
with their true rest offsets so shoulder/elbow/wrist/fingertip lever arms match
the physical skeleton.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_CHANNELS, CANONICAL_SPINE_NECK_141_JOINTS

DEFAULT_TEMPLATE_BVH = Path(
    "data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/2/2_scott_0_93_93.bvh"
)

# Canonical indices of key kinematic endpoints (wrists, elbows, fingertips)
WRIST_CANON_IDX = [6, 28]  # RHand, LHand
ELBOW_CANON_IDX = [5, 27]  # RArm1, LArm1
FINGERTIP_CANON_IDX = [
    9, 13, 17, 21, 24,     # Right M3, R3, P3, I3, T3
    31, 35, 39, 43, 46,    # Left  M3, R3, P3, I3, T3
]


def parse_bvh_skeleton(bvh_path: Path = DEFAULT_TEMPLATE_BVH) -> Tuple[List[Dict], List[int]]:
    """Parse BVH hierarchy and return (all_joints, canon47_to_bvh_idx)."""
    lines = Path(bvh_path).read_text(encoding="utf-8").splitlines()
    stack: List[int] = []
    joints: List[Dict] = []
    ch_cursor = 0

    for ln in lines:
        s = ln.strip()
        if s == "MOTION":
            break
        if s.startswith("ROOT ") or s.startswith("JOINT "):
            name = s.split()[1]
            parent = stack[-1] if stack else -1
            idx = len(joints)
            joints.append(
                {"name": name, "parent": parent, "offset": [0.0, 0.0, 0.0], "ch_start": None, "n_ch": 0}
            )
            stack.append(idx)
        elif s.startswith("End Site"):
            stack.append(-2)
        elif s.startswith("OFFSET ") and stack and stack[-1] >= 0:
            joints[stack[-1]]["offset"] = [float(x) for x in s.split()[1:4]]
        elif s.startswith("CHANNELS ") and stack and stack[-1] >= 0:
            parts = s.split()
            n = int(parts[1])
            joints[stack[-1]]["ch_start"] = ch_cursor
            joints[stack[-1]]["n_ch"] = n
            ch_cursor += n
        elif s == "}":
            stack.pop()

    canon_to_bvh: List[int] = []
    for ci in range(47):
        c0 = CANONICAL_SPINE_NECK_141_CHANNELS[ci * 3]
        matched = [
            ji
            for ji, j in enumerate(joints)
            if j["ch_start"] is not None and j["ch_start"] <= c0 < j["ch_start"] + j["n_ch"]
        ]
        if len(matched) != 1:
            raise RuntimeError(f"Could not uniquely map canonical joint {ci} (ch {c0})")
        canon_to_bvh.append(matched[0])

    return joints, canon_to_bvh


class BeatUpperBodyFK(nn.Module):
    """Differentiable FK: [B, T, 47, 3, 3] local SO(3) -> [B, T, 47, 3] 3D positions (cm)."""

    def __init__(self, bvh_path: Path = DEFAULT_TEMPLATE_BVH):
        super().__init__()
        joints, canon_to_bvh = parse_bvh_skeleton(bvh_path)

        # Keep only the minimal ancestor closure of the 47 canonical joints (sorted topologically)
        needed = set(canon_to_bvh)
        for ji in list(needed):
            p = joints[ji]["parent"]
            while p >= 0 and p not in needed:
                needed.add(p)
                p = joints[p]["parent"]
        kept_bvh_ids = sorted(needed)
        bvh_to_sub = {bvh_id: sub_i for sub_i, bvh_id in enumerate(kept_bvh_ids)}

        self.num_sub = len(kept_bvh_ids)
        self.parents = [
            bvh_to_sub[joints[bvh_id]["parent"]] if joints[bvh_id]["parent"] >= 0 else -1
            for bvh_id in kept_bvh_ids
        ]
        offsets = torch.tensor(
            [joints[bvh_id]["offset"] for bvh_id in kept_bvh_ids], dtype=torch.float32
        )
        self.register_buffer("offsets", offsets)  # [num_sub, 3]

        # Map sub_i -> canonical index (or -1 if fixed identity spacer joint)
        canon_lookup = {bvh_id: ci for ci, bvh_id in enumerate(canon_to_bvh)}
        self.sub_to_canon = [canon_lookup.get(bvh_id, -1) for bvh_id in kept_bvh_ids]
        self.canon_to_sub = [bvh_to_sub[bvh_id] for bvh_id in canon_to_bvh]

    def forward(self, local_rot_mats: torch.Tensor) -> torch.Tensor:
        """local_rot_mats: [B, T, 47, 3, 3] -> positions [B, T, 47, 3] in cm."""
        B, T = local_rot_mats.shape[:2]
        device = local_rot_mats.device
        dtype = local_rot_mats.dtype
        eye = torch.eye(3, device=device, dtype=dtype).view(1, 1, 3, 3).expand(B, T, 3, 3)

        global_rots: List[torch.Tensor] = []
        global_pos: List[torch.Tensor] = []
        offs = self.offsets.to(dtype=dtype)

        for si in range(self.num_sub):
            p = self.parents[si]
            ci = self.sub_to_canon[si]
            local_r = local_rot_mats[:, :, ci] if ci >= 0 else eye
            off = offs[si].view(1, 1, 3, 1)
            if p < 0:
                global_rots.append(local_r)
                global_pos.append(off.squeeze(-1).expand(B, T, 3))
            else:
                p_rot = global_rots[p]
                p_pos = global_pos[p]
                pos_s = p_pos + (p_rot @ off).squeeze(-1)
                rot_s = p_rot @ local_r
                global_rots.append(rot_s)
                global_pos.append(pos_s)

        out = torch.stack([global_pos[si] for si in self.canon_to_sub], dim=2)  # [B, T, 47, 3]
        return out
