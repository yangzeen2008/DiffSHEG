"""Pure metadata core for an already-trained, development-consumed train cache.

All arguments are in-memory text/dictionaries. This module performs no file,
array, model or framework access. Frame intervals use the aligned 15fps source
timeline, never original BVH row numbers. Ranking nominates further continuous
generation coverage; it grants no unobserved-data or statistical admission.
"""
from __future__ import annotations

import copy
import hashlib
import re

SCHEMA="development_source_registry_core_v1"
CACHE_ID="aca2e0b895c84e839f2f08754ceaf7d2"
TEMPORAL_ID="5c1bb1c19c809f92bce38c8a64494f047a03c4beca9926660c5639cb19f9fd5f"
STATS_ID="d11dd16add4bffd64f6cee840bb8695f980abd6133255652df2e2daf6994441d"
SPEAKER_NAMES=("wayne","scott","solomon","lawrence")
FPS=15
LENGTH=34
STRIDE=10
CLIP_COUNT=416
WINDOW_COUNT=38468


class RegistryError(ValueError):
    pass


def require(value,message):
    if not value:
        raise RegistryError(message)


def integer(value,label,*,minimum=0):
    require(type(value) is int and value>=minimum,"Exact nonnegative integer: "+label)
    return value


def equal(value,expected,label):
    require(type(value) is type(expected) and value==expected,"Metadata identity: "+label)


def speaker_of(clip):
    require(type(clip) is str,"Clip string required")
    match=re.fullmatch(r"([1-4])_(wayne|scott|solomon|lawrence)_\d+_\d+_\d+",clip)
    require(match is not None,"Canonical four-speaker clip identity")
    speaker=int(match[1])-1
    require(match[2]==SPEAKER_NAMES[speaker],"Speaker name/id mismatch")
    return speaker


def sample_count(target_frames):
    integer(target_frames,"target frames",minimum=1)
    whole=target_frames//FPS*FPS
    require(whole>=LENGTH,"Clip too short for a cache window")
    return whole,(whole-LENGTH)//STRIDE+1


def build_train_map(temporal,motion,hubert,build_log_text):
    """Verify one fixed v4 train inventory and reconstruct its 416 source rows."""
    require(all(type(item) is dict for item in (temporal,motion,hubert)),"Manifest dictionaries required")
    for key,expected in (("temporal_alignment_version",1),("split","train"),("target_pose_fps",15),
                         ("target_facial_fps",15),("audio_sample_rate",16000),
                         ("gesture_layout","beat_spine_neck_141_canonical_v1"),("clip_count",416),
                         ("skipped_clip_count",0),("skipped_clips",[]),("manifest_id",TEMPORAL_ID)):
        equal(temporal.get(key),expected,"temporal."+key)
    for key,expected in (("cache_version",4),("split","train"),("sample_count",38468),("pose_length",34),
                         ("stride",10),("pose_rep","bvh_rot"),("axis_angle_convention","principal_quaternion_w_nonnegative_v1"),
                         ("axis_angle_stats_id",STATS_ID),("axis_angle_std_floor",.01),("temporal_alignment_version",1),
                         ("temporal_manifest_id",TEMPORAL_ID),("target_pose_fps",15),("target_facial_fps",15),
                         ("audio_sample_rate",16000),("gesture_layout","beat_spine_neck_141_canonical_v1"),("cache_id",CACHE_ID)):
        equal(motion.get(key),expected,"motion."+key)
    for key,expected in (("cache_version",3),("sample_count",38468),("source_lmdb","bvh_rot_cache_len34_stride10"),
                         ("source_motion_cache_version",4),("source_motion_cache_id",CACHE_ID),
                         ("model","facebook/hubert-large-ls960-ft"),("weight_norm_repaired",True),
                         ("sample_rate",16000),("pose_length",34),("stride",10)):
        equal(hubert.get(key),expected,"hubert."+key)
    clips=temporal.get("clips")
    require(type(clips) is list and len(clips)==CLIP_COUNT,"416 ordered temporal clip rows required")
    require(type(build_log_text) is str,"Build log text required")
    marker=re.findall(r"Prepared BEAT train motion cache:\s*(\d+) samples",build_log_text)
    require(marker==[str(WINDOW_COUNT)],"Unique train completion marker/count")
    train=build_log_text[:build_log_text.index("Prepared BEAT train motion cache:")]
    require(re.findall(r"no\. of samples:\s*(\d+)",train)==[str(WINDOW_COUNT)],"Train log total sample count")
    require(re.findall(r"no\. of excluded samples:\s*(\d+)",train)==["0"],"Train log must exclude zero rows")
    chunks=re.split(r"Building cache for Pose\s+(\S+)\s+----",train)
    require(len(chunks)==1+CLIP_COUNT*2,"416 train log blocks required")
    rows=[];seen=set();offset=0
    for ordinal,item in enumerate(clips):
        require(type(item) is dict,"Temporal clip dictionary")
        clip=item.get("clip");speaker=speaker_of(clip)
        require(clip not in seen,"Duplicate temporal clip")
        seen.add(clip)
        equal(item.get("target_fps"),FPS,"clip target fps")
        whole,count=sample_count(item.get("target_frames"))
        logged_clip,block=chunks[1+2*ordinal:3+2*ordinal]
        equal(logged_clip,clip,"Train log source order")
        equal(re.findall(r"(\d+) clips is expected with stride (\d+)",block),[(str(count),str(STRIDE))],"Train log source window count/stride")
        equal(re.findall(r"pose from frame (\d+) to (\d+), length (\d+)",block),[("0",str(whole),str(LENGTH))],"Train log whole-second window support")
        rows.append({"clip":clip,"speaker":speaker,"split":"train","start":offset,"count":count,
                     "end_index_exclusive":offset+count,"target_frames":item["target_frames"],
                     "full_seconds_frames":whole,"target_fps":FPS,"motion_cache_id":CACHE_ID,"temporal_manifest_id":TEMPORAL_ID})
        offset+=count
    require(offset==WINDOW_COUNT and {r["speaker"] for r in rows}==set(range(4)),"Complete train total and four-speaker support")
    return rows


def validated_rows(rows):
    require(type(rows) is list and rows,"Nonempty source row list required")
    seen=set();bounds=[]
    for row in rows:
        require(type(row) is dict,"Source row dictionary")
        clip=row.get("clip");speaker=speaker_of(clip)
        require(clip not in seen,"Duplicate mapped clip")
        seen.add(clip)
        equal(row.get("speaker"),speaker,"Mapped speaker")
        equal(row.get("split"),"train","Mapped original split")
        equal(row.get("target_fps"),FPS,"Mapped time base")
        equal(row.get("motion_cache_id"),CACHE_ID,"Mapped motion identity")
        equal(row.get("temporal_manifest_id"),TEMPORAL_ID,"Mapped temporal identity")
        whole,count=sample_count(row.get("target_frames"))
        equal(row.get("full_seconds_frames"),whole,"Mapped whole-second frames")
        equal(row.get("count"),count,"Mapped window count")
        start=integer(row.get("start"),"Mapped start")
        equal(row.get("end_index_exclusive"),start+count,"Mapped exclusive end")
        bounds.append((start,start+count))
    require(all(a[1]<=b[0] for a,b in zip(sorted(bounds),sorted(bounds)[1:])),"Mapped source intervals must not overlap")
    return rows


def merge_intervals(intervals):
    """Return the half-open union, merging overlap and adjacency exactly once."""
    require(type(intervals) in (list,tuple),"Interval sequence required")
    cleaned=[]
    for interval in intervals:
        require(type(interval) in (list,tuple) and len(interval)==2,"Half-open pair required")
        start,end=interval
        integer(start,"Interval start");integer(end,"Interval end")
        require(start<end,"Nonempty increasing half-open interval required")
        cleaned.append((start,end))
    result=[]
    for start,end in sorted(cleaned):
        if result and start<=result[-1][1]:
            result[-1][1]=max(result[-1][1],end)
        else:
            result.append([start,end])
    return result


def map_indices(rows,clip,indices,cold_start=False):
    """Map exact original-source windows to visible and committed frame unions."""
    validated_rows(rows)
    require(type(cold_start) is bool,"cold_start must be bool")
    source=next((row for row in rows if row["clip"]==clip),None)
    require(source is not None,"Unknown original source clip")
    require(type(indices) in (list,tuple) and indices,"Nonempty original window index sequence")
    last=-1;local=[]
    for index in indices:
        integer(index,"Window index")
        require(index>last,"Window indices must be strictly ordered without duplicates")
        require(source["start"]<=index<source["end_index_exclusive"],"Window index crosses original source bounds")
        local.append(index-source["start"]);last=index
    visible=[];committed=[]
    for ordinal,index in enumerate(local):
        start=index*STRIDE
        require(start+LENGTH<=source["full_seconds_frames"],"Window exceeds whole-second source support")
        visible.append([start,start+LENGTH])
        committed.append([start+(0 if cold_start and ordinal==0 else 20),start+30])
    visible=merge_intervals(visible);committed=merge_intervals(committed)
    return {"clip":clip,"speaker":source["speaker"],"split":"train","window_indices":list(indices),
            "local_window_indices":local,"window_count":len(local),"cold_start":cold_start,
            "visible_frame_intervals15":visible,"committed_frame_intervals15":committed,
            "visible_frame_count":sum(end-start for start,end in visible),
            "committed_frame_count":sum(end-start for start,end in committed),
            "windows_contiguous":all(b==a+1 for a,b in zip(local,local[1:])),"committed_contiguous":len(committed)==1,
            "frame_domain":"aligned_source_frame15","interval_convention":"half_open",
            "statistical_independence_claim":False,"unexamined_or_heldout_claim":False,"model_training_novelty_claim":False}


def rank_candidates(rows,excluded_clips,tag="E174",offset_windows=10,windows=16):
    """Nominate existing train sources for additional closed-loop dev coverage."""
    validated_rows(rows)
    require(type(tag) is str and tag and "\x00" not in tag,"Nonempty ranking tag string")
    require(type(offset_windows) is int and offset_windows==10 and type(windows) is int and windows==16,
            "Fixed 10-window offset and 16-window/180-commit development nomination")
    require(type(excluded_clips) in (list,tuple,set,frozenset) and all(type(clip) is str for clip in excluded_clips),"Explicit metadata exclusion clip strings")
    excluded=set(excluded_clips)
    eligible=[]
    for row in rows:
        if row["clip"] in excluded or row["count"]<offset_windows+windows:
            continue
        indices=list(range(row["start"]+offset_windows,row["start"]+offset_windows+windows))
        support=map_indices([row],row["clip"],indices,cold_start=True)
        require(support["visible_frame_count"]==184 and support["committed_frame_count"]==180 and support["windows_contiguous"],"Nomination exact physical support")
        eligible.append({**copy.deepcopy(row),"window_indices":indices,
                         "selection_sha256":hashlib.sha256((tag+"|"+row["clip"]).encode("utf-8")).hexdigest(),"support":support})
    eligible.sort(key=lambda row:(row["speaker"],row["selection_sha256"],row["clip"]))
    nominated=[];missing=[]
    for speaker in range(4):
        candidates=[row for row in eligible if row["speaker"]==speaker]
        if candidates:nominated.append(copy.deepcopy(candidates[0]))
        else:missing.append(speaker)
    return {"eligible":eligible,"nominated":nominated,"missing_speakers":missing,
            "purpose":"Additional continuous-generation development coverage on already-trained train sources",
            "statistical_independence_claim":False,"unexamined_or_heldout_claim":False,"model_training_novelty_claim":False}
