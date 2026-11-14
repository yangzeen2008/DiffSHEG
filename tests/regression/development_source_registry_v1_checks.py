"""Synthetic stdlib controls for development-source identity and frame support."""
import builtins
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import development_source_registry_v1 as registry


def fixture():
    temporal={"temporal_alignment_version":1,"split":"train","target_pose_fps":15,"target_facial_fps":15,
        "audio_sample_rate":16000,"gesture_layout":"beat_spine_neck_141_canonical_v1","clip_count":416,
        "skipped_clip_count":0,"skipped_clips":[],"manifest_id":registry.TEMPORAL_ID,"clips":[]}
    motion={"cache_version":4,"split":"train","sample_count":38468,"pose_length":34,"stride":10,"pose_rep":"bvh_rot",
        "axis_angle_convention":"principal_quaternion_w_nonnegative_v1","axis_angle_stats_id":registry.STATS_ID,
        "axis_angle_std_floor":.01,"temporal_alignment_version":1,"temporal_manifest_id":registry.TEMPORAL_ID,
        "target_pose_fps":15,"target_facial_fps":15,"audio_sample_rate":16000,
        "gesture_layout":"beat_spine_neck_141_canonical_v1","cache_id":registry.CACHE_ID}
    hubert={"cache_version":3,"sample_count":38468,"source_lmdb":"bvh_rot_cache_len34_stride10",
        "source_motion_cache_version":4,"source_motion_cache_id":registry.CACHE_ID,"model":"facebook/hubert-large-ls960-ft",
        "weight_norm_repaired":True,"sample_rate":16000,"pose_length":34,"stride":10}
    log=[]
    # 196*93 + 220*92 = 38468. Whole-second lengths960 and945
    # give those counts; clip196 has954 aligned frames before truncation.
    for i in range(416):
        speaker=i//104;number=1000+i;clip=f"{speaker+1}_{registry.SPEAKER_NAMES[speaker]}_0_{number}_{number}"
        full,count=(960,93) if i<196 else (945,92)
        temporal["clips"].append({"clip":clip,"target_fps":15,"target_frames":954 if i==196 else full})
        log.extend([f"Building cache for Pose {clip} ----",f"pose from frame 0 to {full}, length 34",f"{count} clips is expected with stride 10"])
    log.extend(["no. of samples: 38468","no. of excluded samples: 0 (0.0%)","Prepared BEAT train motion cache: 38468 samples",
                "Building cache for Pose invalid_val_name ----","99 clips is expected with stride 10"])
    return temporal,motion,hubert,"\n".join(log)


def small_row(clip="1_wayne_0_5_5",start=0,frames=300):
    speaker=int(clip[0])-1;whole=frames//15*15;count=(whole-34)//10+1
    return {"clip":clip,"speaker":speaker,"split":"train","start":start,"count":count,"end_index_exclusive":start+count,
        "target_frames":frames,"full_seconds_frames":whole,"target_fps":15,"motion_cache_id":registry.CACHE_ID,"temporal_manifest_id":registry.TEMPORAL_ID}


class DevelopmentRegistryChecks(unittest.TestCase):
    def test_whole_second_floor_trap_and_exact_complete_train_map(self):
        rows=registry.build_train_map(*fixture())
        self.assertEqual((len(rows),sum(r["count"] for r in rows)),(416,38468))
        self.assertEqual((rows[196]["target_frames"],rows[196]["full_seconds_frames"],rows[196]["count"]),(954,945,92))
        self.assertEqual((954-34)//10+1,93)
        self.assertEqual(rows[-1]["end_index_exclusive"],38468)
        self.assertEqual({r["speaker"] for r in rows},{0,1,2,3})

    def test_exact_v4_cache_and_temporal_hubert_joins(self):
        for index,key,value in ((0,"target_pose_fps",30),(1,"cache_version",3),(1,"cache_id","0"*32),(2,"source_motion_cache_id","0"*32)):
            with self.subTest(index=index,key=key):
                data=list(fixture());data[index][key]=value
                with self.assertRaises(registry.RegistryError):registry.build_train_map(*data)

    def test_duplicate_clip_and_speaker_alias_metadata_rejected(self):
        data=list(fixture());data[0]["clips"][1]=copy.deepcopy(data[0]["clips"][0])
        with self.assertRaises(registry.RegistryError):registry.build_train_map(*data)
        with self.assertRaises(registry.RegistryError):registry.speaker_of("1_scott_0_5_5")

    def test_log_order_counts_and_whole_second_support_bound(self):
        data=list(fixture());names=[r["clip"] for r in data[0]["clips"][:2]]
        for log in (data[3].replace(names[0],"temporary").replace(names[1],names[0]).replace("temporary",names[1]),
                    data[3].replace("92 clips is expected with stride 10","93 clips is expected with stride 10",1),
                    data[3].replace("pose from frame 0 to 945, length 34","pose from frame 0 to 954, length 34",1)):
            with self.subTest(log=log[:80]):
                with self.assertRaises(registry.RegistryError):registry.build_train_map(*data[:3],log)

    def test_train_log_completion_and_excluded_rows_fail_closed(self):
        data=fixture()
        for log in (data[3].replace("38468 samples","38469 samples"),data[3].replace("excluded samples: 0","excluded samples: 1"),
                    data[3]+"\nPrepared BEAT train motion cache: 38468 samples"):
            with self.assertRaises(registry.RegistryError):registry.build_train_map(*data[:3],log)

    def test_metadata_integer_bool_and_short_clip_rejected(self):
        for value in (True,954.,33):
            data=list(fixture());data[0]["clips"][196]["target_frames"]=value
            with self.assertRaises(registry.RegistryError):registry.build_train_map(*data)

    def test_half_open_union_merges_adjacency_overlap_and_duplicates(self):
        source=[[20,30],[0,10],[10,20],[5,15],[0,10],[50,60],[55,70]];snapshot=copy.deepcopy(source)
        self.assertEqual(registry.merge_intervals(source),[[0,30],[50,70]])
        self.assertEqual(source,snapshot);self.assertEqual(registry.merge_intervals([]),[])

    def test_invalid_interval_types_empty_and_negative_rejected(self):
        for bad in ([[True,4]],[[1.,4]],[[4,4]],[[5,4]],[[-1,4]],[[1,2,3]]):
            with self.assertRaises(registry.RegistryError):registry.merge_intervals(bad)

    def test_cold_start16windows_visible184_committed180(self):
        row=small_row(start=90);indices=list(range(100,116))
        support=registry.map_indices([row],row["clip"],indices,cold_start=True)
        self.assertEqual(support["visible_frame_intervals15"],[[100,284]])
        self.assertEqual(support["committed_frame_intervals15"],[[100,280]])
        self.assertEqual((support["visible_frame_count"],support["committed_frame_count"]),(184,180))
        standard=registry.map_indices([row],row["clip"],indices)
        self.assertEqual((standard["committed_frame_intervals15"],standard["committed_frame_count"]),([[120,280]],160))

    def test_sparse_indices_keep_disjoint_support_not180(self):
        row=small_row();support=registry.map_indices([row],row["clip"],[0,5,10],cold_start=True)
        self.assertEqual(support["visible_frame_intervals15"],[[0,34],[50,84],[100,134]])
        self.assertEqual(support["committed_frame_intervals15"],[[0,30],[70,80],[120,130]])
        self.assertEqual((support["visible_frame_count"],support["committed_frame_count"]),(102,50))
        self.assertFalse(support["windows_contiguous"]);self.assertFalse(support["committed_contiguous"])

    def test_original_clip_bounds_forbid_crossing_to_next_source(self):
        a=small_row();b=small_row("2_scott_0_7_7",start=a["end_index_exclusive"])
        for indices in ([a["start"]-1],[a["end_index_exclusive"]],[0,a["end_index_exclusive"]]):
            with self.assertRaises(registry.RegistryError):registry.map_indices([a,b],a["clip"],indices)
        support=registry.map_indices([a,b],a["clip"],[a["end_index_exclusive"]-1])
        self.assertLessEqual(support["visible_frame_intervals15"][-1][1],a["full_seconds_frames"])

    def test_index_bool_float_unordered_duplicate_and_empty_rejected(self):
        row=small_row()
        for indices in ([True],[1.],[2,1],[1,1],[]):
            with self.assertRaises(registry.RegistryError):registry.map_indices([row],row["clip"],indices)
        with self.assertRaises(registry.RegistryError):registry.map_indices([row],row["clip"],[1],cold_start=1)

    def test_mapping_duplicate_sources_and_overlapping_ranges_rejected(self):
        row=small_row()
        with self.assertRaises(registry.RegistryError):registry.map_indices([row,copy.deepcopy(row)],row["clip"],[1])
        other=small_row("2_scott_0_9_9",start=10)
        with self.assertRaises(registry.RegistryError):registry.map_indices([row,other],row["clip"],[1])

    def test_hash_selection_is_metadata_order_independent_and_exclusion_bound(self):
        rows=[];start=0
        for speaker,name in enumerate(registry.SPEAKER_NAMES):
            for number in (8,3):
                row=small_row(f"{speaker+1}_{name}_0_{number}_{number}",start);rows.append(row);start=row["end_index_exclusive"]
        before=copy.deepcopy(rows);excluded={rows[0]["clip"]}
        result=registry.rank_candidates(rows,excluded);reverse=registry.rank_candidates(list(reversed(rows)),excluded)
        self.assertEqual(result,reverse);self.assertEqual(rows,before)
        self.assertEqual([r["speaker"] for r in result["nominated"]],[0,1,2,3])
        for speaker in range(4):
            pool=[r for r in rows if r["speaker"]==speaker and r["clip"] not in excluded]
            expected=min(pool,key=lambda r:(hashlib.sha256(("E174|"+r["clip"]).encode("utf-8")).hexdigest(),r["clip"]))
            self.assertEqual(result["nominated"][speaker]["clip"],expected["clip"])
        self.assertEqual(len(result["eligible"]),7)

    def test_minimum26source_windows_and_missing_speaker_no_invention(self):
        short=small_row(frames=285);self.assertEqual(short["count"],26)
        too_short=small_row("2_scott_0_6_6",start=26,frames=270);self.assertEqual(too_short["count"],24)
        result=registry.rank_candidates([short,too_short],[])
        self.assertEqual(len(result["eligible"]),1);self.assertEqual(result["missing_speakers"],[1,2,3])
        empty=registry.rank_candidates([short],{short["clip"]})
        self.assertEqual((empty["eligible"],empty["nominated"],empty["missing_speakers"]),([],[],[0,1,2,3]))

    def test_utf8_tag_and_hash_tie_break_clip_name(self):
        a=small_row("1_wayne_0_8_8");b=small_row("1_wayne_0_3_3",a["end_index_exclusive"])
        result=registry.rank_candidates([a,b],[],tag="开发E174")
        self.assertEqual(result["eligible"][0]["selection_sha256"],hashlib.sha256(("开发E174|"+result["eligible"][0]["clip"]).encode("utf-8")).hexdigest())
        class EqualHash:
            def hexdigest(self):return "0"*64
        with patch.object(registry.hashlib,"sha256",return_value=EqualHash()):
            self.assertEqual(registry.rank_candidates([a,b],[])["nominated"][0]["clip"],b["clip"])

    def test_nomination_does_not_grant_new_data_or_statistical_admission(self):
        result=registry.rank_candidates([small_row()],[])
        for key in ("statistical_independence_claim","unexamined_or_heldout_claim","model_training_novelty_claim"):
            self.assertIs(result[key],False)
        self.assertNotIn("strict_any_development_consumption_exclusion_applied",result)
        for args in ({"windows":15},{"offset_windows":0},{"offset_windows":True}):
            with self.assertRaises(registry.RegistryError):registry.rank_candidates([small_row()],[],**args)

    def test_pure_core_has_no_file_access_framework_or_input_mutation(self):
        data=fixture();snapshot=copy.deepcopy(data)
        with patch.object(builtins,"open",side_effect=AssertionError("file access")):
            rows=registry.build_train_map(*data);registry.rank_candidates(rows,[])
        self.assertEqual(data,snapshot);self.assertNotIn("numpy",sys.modules);self.assertNotIn("torch",sys.modules);self.assertNotIn("lmdb",sys.modules)
        encoded=json.dumps(rows,allow_nan=False)
        self.assertIn("aligned",registry.map_indices(rows,rows[0]["clip"],[rows[0]["start"]])["frame_domain"])
        self.assertTrue(encoded)


if __name__=="__main__":unittest.main(verbosity=2)
