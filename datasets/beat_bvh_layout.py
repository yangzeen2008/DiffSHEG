"""Authoritative BVH channel layouts used by the local BEAT caches."""

from __future__ import annotations


# Zero-based channels in the original 228-channel BEAT BVH motion row.
#
# Important: this is the layout written by preprocess_beat.py for the
# beat_4english_15_141_sync_v1 cache.  It is intentionally not the older
# data_tools.joints_list["spine_neck_141"] layout.  Treating the two layouts
# as interchangeable writes rotations into the wrong bones and produces an
# apparent T-pose even when the model output is valid.
SYNC_V1_141_CHANNELS = (
    3, 4, 5,       # Hips
    6, 7, 8,       # Spine
    9, 10, 11,     # Spine1
    12, 13, 14,    # Spine2
    15, 16, 17,    # Spine3
    18, 19, 20,    # Neck
    24, 25, 26,    # Head
    30, 31, 32,    # RightShoulder
    33, 34, 35,    # RightArm
    36, 37, 38,    # RightForeArm
    39, 40, 41,    # RightHand
    42, 43, 44,    # RightHandMiddle1
    45, 46, 47,    # RightHandMiddle2
    48, 49, 50,    # RightHandMiddle3
    57, 58, 59,    # RightHandRing1
    60, 61, 62,    # RightHandRing2
    63, 64, 65,    # RightHandRing3
    72, 73, 74,    # RightHandPinky1
    75, 76, 77,    # RightHandPinky2
    78, 79, 80,    # RightHandPinky3
    84, 85, 86,    # RightHandIndex
    87, 88, 89,    # RightHandIndex1
    90, 91, 92,    # RightHandIndex2
    93, 94, 95,    # RightHandIndex3
    99, 100, 101,  # RightHandThumb1
    102, 103, 104, # RightHandThumb2
    105, 106, 107, # RightHandThumb3
    111, 112, 113, # LeftShoulder
    114, 115, 116, # LeftArm
    117, 118, 119, # LeftForeArm
    120, 121, 122, # LeftHand
    123, 124, 125, # LeftHandMiddle1
    126, 127, 128, # LeftHandMiddle2
    129, 130, 131, # LeftHandMiddle3
    138, 139, 140, # LeftHandRing1
    141, 142, 143, # LeftHandRing2
    144, 145, 146, # LeftHandRing3
    153, 154, 155, # LeftHandPinky1
    156, 157, 158, # LeftHandPinky2
    159, 160, 161, # LeftHandPinky3
    165, 166, 167, # LeftHandIndex
    168, 169, 170, # LeftHandIndex1
    171, 172, 173, # LeftHandIndex2
    174, 175, 176, # LeftHandIndex3
    180, 181, 182, # LeftHandThumb1
    183, 184, 185, # LeftHandThumb2
    186, 187, 188, # LeftHandThumb3
)

SYNC_V1_LAYOUT_ID = "beat_sync_v1_141_channels_v1"

# Canonical layout used by the original DiffSHEG `spine_neck_141` target.
# New caches must use this layout instead of silently reusing the sync-v1
# legacy selection above.
CANONICAL_SPINE_NECK_141_CHANNELS = (
    6, 7, 8, 18, 19, 20, 21, 22, 23, 30, 31, 32,
    33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    45, 46, 47, 48, 49, 50, 54, 55, 56, 57, 58, 59,
    60, 61, 62, 63, 64, 65, 69, 70, 71, 72, 73, 74,
    75, 76, 77, 78, 79, 80, 84, 85, 86, 87, 88, 89,
    90, 91, 92, 93, 94, 95, 99, 100, 101, 102, 103, 104,
    105, 106, 107, 111, 112, 113, 114, 115, 116, 117, 118, 119,
    120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131,
    135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146,
    150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161,
    165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176,
    180, 181, 182, 183, 184, 185, 186, 187, 188,
)
CANONICAL_SPINE_NECK_141_LAYOUT_ID = "beat_spine_neck_141_canonical_v1"

CANONICAL_SPINE_NECK_141_JOINTS = (
    "Spine", "Neck", "Neck1",
    "RShoulder", "RArm", "RArm1", "RHand",
    "RHandM1", "RHandM2", "RHandM3",
    "RHandR", "RHandR1", "RHandR2", "RHandR3",
    "RHandP", "RHandP1", "RHandP2", "RHandP3",
    "RHandI", "RHandI1", "RHandI2", "RHandI3",
    "RHandT1", "RHandT2", "RHandT3",
    "LShoulder", "LArm", "LArm1", "LHand",
    "LHandM1", "LHandM2", "LHandM3",
    "LHandR", "LHandR1", "LHandR2", "LHandR3",
    "LHandP", "LHandP1", "LHandP2", "LHandP3",
    "LHandI", "LHandI1", "LHandI2", "LHandI3",
    "LHandT1", "LHandT2", "LHandT3",
)

SYNC_V1_141_JOINTS = (
    "Hips", "Spine", "Spine1", "Spine2", "Spine3", "Neck", "Head",
    "RShoulder", "RArm", "RArm1", "RHand",
    "RHandM1", "RHandM2", "RHandM3",
    "RHandR1", "RHandR2", "RHandR3",
    "RHandP1", "RHandP2", "RHandP3",
    "RHandI", "RHandI1", "RHandI2", "RHandI3",
    "RHandT1", "RHandT2", "RHandT3",
    "LShoulder", "LArm", "LArm1", "LHand",
    "LHandM1", "LHandM2", "LHandM3",
    "LHandR1", "LHandR2", "LHandR3",
    "LHandP1", "LHandP2", "LHandP3",
    "LHandI", "LHandI1", "LHandI2", "LHandI3",
    "LHandT1", "LHandT2", "LHandT3",
)

if len(SYNC_V1_141_CHANNELS) != 141:
    raise RuntimeError("The sync-v1 BEAT layout must contain 141 channels")
if len(set(SYNC_V1_141_CHANNELS)) != 141:
    raise RuntimeError("The sync-v1 BEAT layout contains duplicate channels")
if len(SYNC_V1_141_JOINTS) != 47:
    raise RuntimeError("The sync-v1 BEAT layout must contain 47 joints")
if len(CANONICAL_SPINE_NECK_141_CHANNELS) != 141:
    raise RuntimeError("The canonical BEAT layout must contain 141 channels")
if len(set(CANONICAL_SPINE_NECK_141_CHANNELS)) != 141:
    raise RuntimeError("The canonical BEAT layout contains duplicate channels")
if len(CANONICAL_SPINE_NECK_141_JOINTS) != 47:
    raise RuntimeError("The canonical BEAT layout must contain 47 joints")
