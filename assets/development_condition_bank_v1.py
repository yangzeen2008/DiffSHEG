"""Pure NumPy validation of a four-source development condition bank.

This module accepts arrays and already-fixed source metadata in memory. It does
not read a cache, file, checkpoint, model or framework. Mel and HuBERT features
come from independent window crops and need not agree across overlapping time.
"""
from __future__ import annotations

import re
import numpy as np

SCHEMA="development_condition_bank_core_v1"
BANK_SPEC={
    "audio":("float32",(4,16,36266)),"mel":("float32",(4,16,34,128)),
    "hubert":("float32",(4,16,34,1024)),"speaker":("int32",(4,16,1)),
    "target":("float32",(4,16,34,192)),"target_joined":("float32",(4,184,192)),
    "raw_gt_axis_angle":("float64",(4,184,141)),"raw_gt_face":("float64",(4,184,51)),
    "aa_mean":("float32",(141,)),"aa_std":("float32",(141,)),
    "face_mean":("float32",(51,)),"face_std":("float32",(51,)),
    "official_aa_mean":("float64",(141,)),"official_aa_std":("float64",(141,)),
    "official_face_mean":("float64",(51,)),"official_face_std":("float64",(51,))}
FPS=15
AUDIO_RATE=16000
SOURCE_START=100
ROTATION_TOLERANCE_DEG=1e-4
FACE_TOLERANCE=1e-6
SPEAKER_NAMES=("wayne","scott","solomon","lawrence")


class BankError(ValueError):
    pass


def require(value,message):
    if not value:raise BankError(message)


def exact_int(value,expected,label):
    require(type(value) is int and value==expected,"Exact integer: "+label)


def bitwise_equal(left,right):
    return left.dtype==right.dtype and left.shape==right.shape and left.tobytes(order="C")==right.tobytes(order="C")


def validate_clips(clips):
    require(type(clips) is list and len(clips)==4,"Four fixed source metadata rows required")
    seen=set();audit=[];bounds=[]
    for speaker,row in enumerate(clips):
        require(type(row) is dict,"Clip metadata dictionary required")
        clip=row.get("clip")
        require(type(clip) is str and re.fullmatch(r"([1-4])_(wayne|scott|solomon|lawrence)_\d+_\d+_\d+",clip) is not None,"Canonical source clip id")
        require(clip not in seen,"Duplicate source clip")
        seen.add(clip)
        require(clip.startswith(f"{speaker+1}_{SPEAKER_NAMES[speaker]}_"),"Fixed speaker0..3/source order")
        exact_int(row.get("speaker"),speaker,"clip speaker")
        exact_int(row.get("source_start_frame15"),100,"source start frame15")
        exact_int(row.get("common_frames"),180,"common frames")
        indices=row.get("window_indices")
        require(type(indices) is list and len(indices)==16 and all(type(i) is int and i>=0 for i in indices),"16 exact integer window indices")
        require(all(b==a+1 for a,b in zip(indices,indices[1:])),"16 windows must be ordered and consecutive")
        require(type(row.get("start")) is int and row["start"]>=0 and type(row.get("count")) is int and row["count"]>=26,
                "Complete original source bounds are mandatory")
        require(type(row.get("target_frames")) is int and row["target_frames"]>0,"Original aligned target frame count required")
        whole=row["target_frames"]//15*15
        require(whole>=284,"184-frame visible support must remain within whole-second source")
        exact_int(row["count"],(whole-34)//10+1,"original source recomputed window count")
        require(indices==list(range(row["start"]+10,row["start"]+26)) and indices[-1]<row["start"]+row["count"],
                "Indices match100-frame source offset and remain in original clip")
        if "end_index_exclusive" in row:
            exact_int(row["end_index_exclusive"],row["start"]+row["count"],"original source exclusive end")
        if "full_seconds_frames" in row:
            exact_int(row["full_seconds_frames"],whole,"original source whole-second frame count")
        bounds.append((row["start"],row["start"]+row["count"]))
        audit.append({"clip":clip,"speaker":speaker,"window_indices":indices[:],"source_start_frame15":100,"common_frames":180,
                      "visible_source_frame_intervals15":[[100,284]],"committed_source_frame_intervals15":[[100,280]],
                      "start":row["start"],"count":row["count"],"target_frames":row["target_frames"],"full_seconds_frames":whole,
                      "source_bounds_checked_in_this_core":True})
    ordered=sorted(bounds)
    require(all(a[1]<=b[0] for a,b in zip(ordered,ordered[1:])),"Four original source cache ranges must not overlap")
    return audit


def quaternions(vector):
    """Rotation vector to normalized scalar-last quaternion, stable at zero/pi."""
    vectors=vector.reshape(4,184,47,3)
    length=np.hypot(np.hypot(vectors[...,0],vectors[...,1]),vectors[...,2])[...,None]
    result=np.concatenate((vectors*(.5*np.sinc(length/(2*np.pi))),np.cos(length/2)),axis=-1)
    require(np.isfinite(result).all(),"Finite quaternion conversion")
    norm=np.sqrt(np.sum(result*result,axis=-1,keepdims=True))
    require(np.isfinite(norm).all() and (norm>0).all(),"Finite nonzero quaternion norm")
    return result/norm


def rotation_error_deg(left,right):
    """Principal SO(3) distance via relative quaternion atan2, antipodal-safe."""
    q,r=quaternions(left),quaternions(right)
    qv,rv=q[...,:3],r[...,:3]
    relative_v=q[...,3,None]*rv-r[...,3,None]*qv-np.cross(qv,rv)
    relative_w=q[...,3]*r[...,3]+np.sum(qv*rv,axis=-1)
    length=np.hypot(np.hypot(relative_v[...,0],relative_v[...,1]),relative_v[...,2])
    angles=np.rad2deg(2*np.arctan2(length,np.abs(relative_w)))
    require(np.isfinite(angles).all(),"Finite relative quaternion rotation error")
    return angles


def validate_bank(bank,clips):
    """Validate exact shapes, window provenance, statistics and physical GT."""
    require(type(bank) is dict and set(bank)==set(BANK_SPEC),"Exact16 bank field keys")
    clip_audit=validate_clips(clips)
    descriptors={}
    for name,(dtype,shape) in BANK_SPEC.items():
        value=bank[name]
        require(type(value) is np.ndarray and value.dtype==np.dtype(dtype) and value.shape==shape,"Exact array dtype/shape: "+name)
        require(np.isfinite(value).all(),"Finite array: "+name)
        descriptors[name]={"dtype":str(value.dtype),"shape":list(value.shape),"bytes":value.nbytes}
    require((bank["aa_std"]>=np.float32(.01)).all() and (bank["face_std"]>0).all(),"Effective AA floor/positive face std")
    require((bank["official_aa_std"]>0).all() and (bank["official_face_std"]>0).all(),"Positive original official statistics std")
    for speaker in range(4):
        require((bank["speaker"][speaker,:,0]==speaker).all(),"All16 windows share their original speaker identity")
    target=bank["target"]
    require(bitwise_equal(target[:,1:,:24],target[:,:-1,10:34]),"Target24-frame overlap must be bitwise identical")
    joined=np.concatenate([target[:,0]]+[target[:,wi,24:34] for wi in range(1,16)],axis=1)
    require(bitwise_equal(joined,bank["target_joined"]),"184 unique target frames: first34 then later last10")
    decoded_aa=joined[...,:141].astype(np.float64)*bank["aa_std"].astype(np.float64)+bank["aa_mean"].astype(np.float64)
    decoded_face=joined[...,141:].astype(np.float64)*bank["face_std"].astype(np.float64)+bank["face_mean"].astype(np.float64)
    errors=rotation_error_deg(decoded_aa,bank["raw_gt_axis_angle"])
    maximum_rotation=float(np.max(errors));maximum_face=float(np.max(np.abs(decoded_face-bank["raw_gt_face"])))
    require(maximum_rotation<=ROTATION_TOLERANCE_DEG,"Physical SO3 GT mismatch beyond1e-4 degree")
    require(maximum_face<=FACE_TOLERANCE,"Physical face GT mismatch beyond1e-6")
    # Integer division is floor for these nonnegative times. Differences must
    # alternate10666/10667 as real15fps physical crop starts demand.
    starts=[((SOURCE_START+10*wi)*AUDIO_RATE)//FPS for wi in range(16)]
    offsets=[b-a for a,b in zip(starts,starts[1:])]
    overlap_counts=[]
    for wi,offset in enumerate(offsets):
        remaining=36266-offset
        require(bitwise_equal(bank["audio"][:,wi,offset:],bank["audio"][:,wi+1,:remaining]),"Waveform crop overlap at floor-derived sample offset/window"+str(wi))
        overlap_counts.append(remaining)
    return {"schema":SCHEMA,"status":"PASS_NUMPY_CONDITION_BANK_METADATA_AND_VALUES","arrays":descriptors,
            "total_array_bytes":sum(item["bytes"] for item in descriptors.values()),"clips":clip_audit,
            "target_overlap":{"adjacent_source_window_pairs":60,"overlap_frames_per_pair":24,"coefficient_comparisons":4*15*24*192,"bitwise_equal":True},
            "target_joined":{"frames":184,"ownership":"first34 then each later window last10 (24:34)","bitwise_equal":True},
            "physical_gt":{"rotation_comparisons":4*184*47,"maximum_rotation_error_deg":maximum_rotation,
                "rotation_tolerance_deg":ROTATION_TOLERANCE_DEG,"face_coefficient_comparisons":4*184*51,
                "maximum_face_abs_error":maximum_face,"face_tolerance":FACE_TOLERANCE,"rotation_method":"relative normalized quaternion2atan2(vector norm,abs scalar)"},
            "audio_overlap":{"sample_rate":AUDIO_RATE,"start_samples":starts,"adjacent_offsets_samples":offsets,
                "overlap_samples_per_pair":overlap_counts,"adjacent_source_window_pairs":60,"sample_comparisons":4*sum(overlap_counts),"bitwise_equal":True},
            "independent_crop_features":{"mel_overlap_equality_required":False,"hubert_overlap_equality_required":False},
            "input_arrays_mutated":False,"file_or_cache_access":False,"model_calls":0,"gpu_calls":0,
            "statistical_independence_claim":False,"unexamined_or_heldout_claim":False,"training_admission":False}
