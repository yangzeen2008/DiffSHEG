"""One bounded synthetic-JSON semantics attempt, not motion/quality evidence.

All numbers, targets, noise/capture digests and source definitions are invented.
No old score, label, capture or checkpoint is loaded. Only the new pure decision
and the consumer's lossless pack/unpack methods are exercised, never collect/run.
"""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'logs/c010_auxiliary_bundle_quality_semantics_CPU_20261102'
sys.path.insert(0, str(ROOT))

MAX_SECONDS = 60
MAX_RSS = 512 << 20
MAX_OUTPUT = 32 << 20


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def binding(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    if OUT.exists():
        raise RuntimeError('Exclusive single attempt; preserve prior result, no retry')
    OUT.mkdir()
    started = time.monotonic()
    counters = dict(evaluate_calls=0, aggregation_boundary_calls=0, storage_roundtrips=0,
                    storage_negative_checks=0, research_payload_read_attempts=0,
                    model_calls=0, backward_or_VJP=0, optimizer_updates=0,
                    physical_metric_calls=0, real_quality_scores=0, old_tests_repeated=0)
    written = 0

    def audit(event, args):
        if event == 'import' and args[0].split('.')[0] in ('torch', 'numpy', 'models', 'trainers', 'datasets'):
            raise RuntimeError('Numerical/model import forbidden in synthetic JSON attempt')
        if event != 'open':
            return
        path = args[0]
        if not isinstance(path, (str, bytes)):
            return
        p = Path(os.fsdecode(path)).resolve()
        mode, flags = args[1], args[2]
        write = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
        if write and not p.is_relative_to(OUT):
            raise RuntimeError('Write outside owned synthetic output')
        if not write and p.suffix.lower() in ('.npz', '.npy', '.tar', '.pt', '.pth', '.bvh', '.lmdb', '.mdb'):
            counters['research_payload_read_attempts'] += 1
            raise RuntimeError('Research payload read forbidden')

    sys.addaudithook(audit)
    import psutil
    from utils import c010_auxiliary_bundle_prepare_v1 as C
    from utils import c010_arm_screen_gate as G
    from utils import c010_auxiliary_bundle_quality_v1 as Q
    from assets.consume_c010_auxiliary_bundle_quality_v1 import Consumer

    process = psutil.Process()

    def check():
        assert time.monotonic()-started < MAX_SECONDS, 'CPU wall cap'
        assert process.memory_info().rss <= MAX_RSS, 'CPU RSS cap'
        assert written <= MAX_OUTPUT, 'Output byte cap'
        assert counters['evaluate_calls'] <= 28, 'Fixed 28 synthetic decision calls'
        assert not any(k.split('.')[0] in ('torch', 'numpy', 'models', 'trainers', 'datasets') for k in sys.modules)

    def save(name, value, *, terminal=False):
        nonlocal written
        if not terminal:
            check()
        raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
        assert len(raw) <= 1 << 20 and written+len(raw) <= MAX_OUTPUT
        with (OUT/name).open('xb') as stream:
            stream.write(raw)
        written += len(raw)

    prior = read(ROOT/'logs/c010_auxiliary_bundle_quality_CPU_20261102/final_handoff_v1.json')
    assert prior['status'] == 'JOINT_QUALITY_WIRING_IMPLEMENTED_STATIC_ONLY_NOT_EVALUATED'
    frozen = prior['artifacts']+prior['new_sources']+prior['immutable_bindings_verified']+[prior['record']]
    frozen += [binding(ROOT/'logs/c010_auxiliary_bundle_quality_CPU_20261102/final_handoff_v1.json')]
    frozen = list({r['path']:r for r in frozen}.values())
    for row in frozen:
        assert binding(row['path']) == {k:row[k] for k in ('path', 'bytes', 'sha256')}
    save('plan_v1.json', dict(origin='synthetic_fixture', scope='New JSON semantics only; invented scalars/metadata',
        limits=dict(seconds=MAX_SECONDS, RSS_bytes=MAX_RSS, output_bytes=MAX_OUTPUT),
        entry_source=binding(Path(__file__)), maximum_synthetic_decision_calls=28,
        inherited_sources_unchanged=frozen, training_authorized=False, automatic_retry=False,
        consumer_collect_called=False, consumer_run_called=False, scoring_labels_read=False,
        no_actual_geometry_or_motion_in_fixture=True))

    sources = {case['source_key']: dict(synthetic_source_only=True, key=case['source_key']) for case in C.cases()}

    def definition(source):
        return dict(schema='c010_arm_motion_metrics_v1', fps=15, unique_committed_frames=60,
            world_root_policy='fixed_zero_unmodeled_identity', skeleton_offset_unit='centimeter',
            world_amplitude_pair_policy='unique_unordered_without_self',
            native_SO3_amplitude_pair_policy='ordered_including_self',
            target_digest_binds_normalized_labels_statistics_skeleton=True,
            world_metrics_do_not_cover_finger_landmarks_orientation_or_contact=True,
            capture_digest_is_canonical_array_not_file=True,
            source_metadata_sha256=C.digest(source), statistics_sha256=C.digest('invented shared normalization'),
            segment_derivative_endpoints={component:{'first_0:30':list(range(i % 4, 30)),
                'later_30:60':list(range(30, 60))} for i,component in enumerate(G.GESTURE_COMPONENTS+G.FACE_COMPONENTS)})

    def fixture():
        records, receipts = [], []
        for case in C.cases():
            conditions = C.digest(['invented conditions', case['source_key']])
            noise = C.digest(['invented noise', case['id']])
            for track, value in (('E9',100.0), ('A_nine',81.0), ('B_four',64.0)):
                metric = dict(native173={key:value for key in sorted(G.native_fields())},
                    segment_errors={key:value for key in sorted(G.segment_fields())},
                    world_hand_errors={key:value for key in sorted(G.world_fields())},
                    self_motion={key:dict(prediction_energy=value, target_energy=25.0) for key in sorted(G.self_fields())},
                    target_sha256=C.digest(['invented target',case['source_key']]),
                    conditions_sha256=conditions, noise_sha256=noise,
                    capture_sha256=C.digest(['invented capture',case['id'],track]),
                    measurement_definition=definition(sources[case['source_key']]))
                packet = dict(origin='synthetic_fixture',status='SYNTHETIC_METRICS_ONLY',metrics=metric,
                    model_calls=0,optimizer_updates=0,runtime_and_protection_receipts_created=False,
                    quality_admission='NOT_EVALUATED',frozen_math_bindings=Q.FROZEN_MATH,
                    input_bundle_sha256=C.digest(['invented bundle',case['id'],track]),
                    metadata_sha256=C.digest(['invented metadata',case['id'],track]))
                records.append(dict(case=copy.deepcopy(case),track=track,packet=packet))
                receipts.append(dict(case_id=case['id'],track=track,status='GENERATION_COMPLETE',frames=60,
                    split='val',cache_id=C.VAL_CACHE_ID,mode='cold_self_history',label_payload_reads=0,
                    conditions_sha256=conditions,noise_sha256=noise,
                    committed_sha256=C.digest(['invented committed motion',case['id'],track])))
        return dict(schema=Q.SCHEMA,origin='synthetic_fixture',structural_protection=Q.STRUCTURE,
            motion_cache_id=C.VAL_CACHE_ID,precision='float32',parent_checkpoint_sha256=Q.PARENT_SHA256,
            rule_bindings=Q.FROZEN_RULES,generation_receipts=receipts,sources=copy.deepcopy(sources),records=records)

    base = fixture()
    outcomes = []
    detail = None

    def metric(payload, track='B_four', case_number=0):
        return next(r['packet']['metrics'] for r in payload['records']
                    if r['track']==track and r['case']['id']==C.cases()[case_number]['id'])

    def complete(result):
        assert set(result['comparisons']) == {'A_vs_E9','B_vs_E9','B_vs_A'}
        assert (result['source_count'],result['seed_cases'],result['scoring_records']) == (5,10,30)
        total=0
        for comparison in result['comparisons'].values():
            rows=comparison['all_cost_differences']
            assert len(rows)==2890 and len(comparison['benefit_checks'])==5
            assert len({(r['clip'],r['seed'],r['metric']) for r in rows})==2890
            assert all(r['delta']==r['candidate']-r['baseline'] for r in rows)
            assert comparison['regressions']==[r for r in rows if r['candidate']>r['baseline']]
            total+=len(rows)
        assert total==8670

    def evaluate(name, payload, assertion, *, incomplete=False, retain=False):
        nonlocal detail
        check()
        counters['evaluate_calls']+=1
        check()
        result=Q.evaluate(payload)
        assert result['status']=='SYNTHETIC_DECISION_ONLY',name+' synthetic identity upgraded'
        assert result['runtime_admission']=='NOT_EVALUATED' and result['producer_authenticated'] is False
        assert result['default_promotion'] is False and result['automatic_training_extension'] is False
        assert (result['decision']=='INCOMPLETE_EVIDENCE_STOP')==incomplete,(name,result.get('errors'))
        if not incomplete:
            complete(result)
        assertion(result)
        summary=dict(name=name,status='PASS_SYNTHETIC_CHECK_ONLY',synthetic_decision_status=result['status'],
            decision=result['decision'],errors=result['errors'],input_sha256=C.digest(payload),
            comparison_gates={k:v['numerical_gate'] for k,v in result.get('comparisons',{}).items()},
            regression_counts={k:len(v['regressions']) for k,v in result.get('comparisons',{}).items()},
            all_cost_rows=sum(len(v['all_cost_differences']) for v in result.get('comparisons',{}).values()),
            benefit_checks={k:v['benefit_checks'] for k,v in result.get('comparisons',{}).items()})
        outcomes.append(summary)
        save('case_%02d.json'%len(outcomes),summary)
        if retain:
            detail=result
        return result

    def require(condition):
        assert condition

    try:
        evaluate('complete_joint_gain_and_synthetic_identity',copy.deepcopy(base),
            lambda r:require(r['A_qualified_this_panel_only'] and r['B_qualified_this_panel_only']
                             and r['B_incremental_support_this_panel_only']))
        p=copy.deepcopy(base)
        for row in p['records']:
            if row['track']!='E9':
                e9=metric(p,'E9',next(i for i,c in enumerate(C.cases()) if c['id']==row['case']['id']))
                for field in ('native173','segment_errors','world_hand_errors','self_motion'):
                    row['packet']['metrics'][field]=copy.deepcopy(e9[field])
        evaluate('identical_motion_cannot_pass_gain_gate',p,
            lambda r:require(r['decision']=='NO_QUALIFIED_RECIPE_THIS_PANEL'
                             and not r['B_incremental_support_this_panel_only']))

        families=[('native173','component_mse/face_reconstruction/full/mouth_jaw'),
                  ('segment_errors','gesture_jerk/later_30:60/left_fingers'),
                  ('world_hand_errors','position_RMS_error_cm/seam/LeftHand')]
        for profile,field in families:
            p=copy.deepcopy(base)
            metric(p)[profile][field]=math.nextafter(100.0,math.inf)
            evaluate('one_ULP_regression_'+profile,p,
                lambda r:require(r['comparisons']['B_vs_E9']['numerical_gate']=='REGRESSION_STOP'
                    and len(r['comparisons']['B_vs_E9']['regressions'])==1
                    and not r['B_qualified_this_panel_only'] and not r['B_incremental_support_this_panel_only']),
                retain=profile=='world_hand_errors')
        p=copy.deepcopy(base)
        for row in p['records']:
            if row['track']=='B_four':
                m=row['packet']['metrics']
                for side in G.ARMS:m['self_motion']['gesture_jerk/interior/'+side]['prediction_energy']=.01
        metric(p)['native173'][G.FULL_AMPLITUDE+'left_arm']=201.0
        evaluate('much_lower_jerk_but_worse_amplitude_stops',p,
            lambda r:require(r['comparisons']['B_vs_E9']['numerical_gate']=='REGRESSION_STOP'
                             and not r['B_incremental_support_this_panel_only']))
        p=copy.deepcopy(base)
        field='position_RMS_error_cm/seam/LeftHand'
        metric(p,'A_nine')['world_hand_errors'][field]=200.0
        metric(p)['world_hand_errors'][field]=150.0
        evaluate('B_better_than_A_but_worse_than_E9_not_incremental',p,
            lambda r:require(not r['comparisons']['B_vs_A']['regressions']
                and all(c['passed'] for c in r['comparisons']['B_vs_A']['benefit_checks'])
                and not r['B_incremental_support_this_panel_only']))
        p=copy.deepcopy(base)
        metric(p,'A_nine')['world_hand_errors'][field]=50.0
        evaluate('B_qualified_vs_E9_but_costlier_than_A_not_incremental',p,
            lambda r:require(r['B_qualified_this_panel_only'] and r['comparisons']['B_vs_A']['regressions']
                             and not r['B_incremental_support_this_panel_only']))
        p=copy.deepcopy(base)
        for i,case in enumerate(C.cases()):
            a,b=metric(p,'A_nine',i),metric(p,'B_four',i)
            for field in ('native173','segment_errors','world_hand_errors','self_motion'):b[field]=copy.deepcopy(a[field])
        evaluate('B_equal_to_qualified_A_is_not_incremental',p,
            lambda r:require(r['B_qualified_this_panel_only'] and not r['B_incremental_support_this_panel_only']))

        for above in (False,True):
            p=copy.deepcopy(base)
            rms=9.500001 if above else 9.5
            amp=95.000001 if above else 95.0
            for row in p['records']:
                if row['track']!='E9':
                    m=row['packet']['metrics']
                    for side in G.ARMS:
                        m['self_motion']['gesture_jerk/interior/'+side]['prediction_energy']=rms*rms
                        m['native173']['component_mse/gesture_pose/full/'+side]=rms*rms
                        m['native173'][G.FULL_AMPLITUDE+side]=amp
            evaluate('subthreshold_gain_fails' if above else 'exact_five_percent_threshold_passes',p,
                lambda r,above=above:require(r['B_qualified_this_panel_only'] is (not above)))
        p=copy.deepcopy(base)
        for row in p['records']:
            m=row['packet']['metrics']
            for side in G.ARMS:
                m['self_motion']['gesture_jerk/interior/'+side]['prediction_energy']=0.0
                m['native173']['component_mse/gesture_pose/full/'+side]=0.0
                m['native173'][G.FULL_AMPLITUDE+side]=0.0
        evaluate('zero_jerk_pose_baseline_is_not_five_percent_gain',p,
            lambda r:require(not r['B_qualified_this_panel_only']
                and [c['passed'] for c in r['comparisons']['B_vs_E9']['benefit_checks']]==[False,True,False,True,False]))

        energies=[0.,4.,9.,25.,36.,64.,100.,144.,225.,289.]
        p=copy.deepcopy(base)
        for i,_ in enumerate(C.cases()):
            for track,scale in (('E9',1.0),('A_nine',.81),('B_four',.64)):
                m=metric(p,track,i)
                for side in G.ARMS:
                    m['self_motion']['gesture_jerk/interior/'+side]['prediction_energy']=energies[i]*scale
                    m['native173']['component_mse/gesture_pose/full/'+side]=energies[i]*scale
                    m['native173'][G.FULL_AMPLITUDE+side]=(i+1)*scale
        result=evaluate('balanced_fixed_panel_energy_pooling_not_mean_RMS',p,lambda r:None)
        core=result['comparisons']['B_vs_E9']['benefit_checks']
        expected=math.sqrt(math.fsum(energies)/10)
        for index in (0,2,4):
            assert math.isclose(core[index]['baseline'],expected,rel_tol=1e-12)
            assert math.isclose(core[index]['candidate'],.8*expected,rel_tol=1e-12)
        for index in (1,3):assert core[index]['baseline']==5.5
        # Balanced full-panel weights cannot distinguish source pooling from flat
        # cases. Exercise the delegated math on an explicitly NON-admissible toy.
        rows={}
        for clip,seeds,value in (('sparse',[1],1.0),('dense',[1,2,3],9.0)):
            for seed in seeds:
                baseline=copy.deepcopy(metric(base,'E9'))
                candidate=copy.deepcopy(metric(base,'A_nine'))
                for side in G.ARMS:
                    baseline['self_motion']['gesture_jerk/interior/'+side]['prediction_energy']=value
                    candidate['self_motion']['gesture_jerk/interior/'+side]['prediction_energy']=.81*value
                    baseline['native173']['component_mse/gesture_pose/full/'+side]=value
                    candidate['native173']['component_mse/gesture_pose/full/'+side]=.81*value
                    baseline['native173'][G.FULL_AMPLITUDE+side]=value
                    candidate['native173'][G.FULL_AMPLITUDE+side]=.81*value
                rows[clip,seed]=dict(baseline=baseline,candidate=candidate)
        counters['aggregation_boundary_calls']+=1
        toy=Q._core(rows,['sparse','dense'],dict(sparse=[1],dense=[1,2,3]))
        assert all(math.isclose(toy[i]['baseline'],math.sqrt(5),rel_tol=1e-12) for i in (0,2,4))
        assert all(toy[i]['baseline']==5 for i in (1,3))
        save('aggregation_boundary_v1.json',dict(status='PASS_SYNTHETIC_MATH_BOUNDARY_ONLY',
            not_an_admissible_fixed_panel=True,seeds_per_source=[1,3],source_equal_energy=5.0,
            incorrect_flat_case_energy=7.0,checks=toy,balanced_panel_cannot_disambiguate_these_weights=True))

        invalid=[]
        p=copy.deepcopy(base);p['records'].pop();invalid.append(('missing_track',p))
        p=copy.deepcopy(base);p['generation_receipts'].pop();invalid.append(('missing_generation_declaration',p))
        p=copy.deepcopy(base);p['records'][1]=copy.deepcopy(p['records'][0]);invalid.append(('duplicate_record',p))
        p=copy.deepcopy(base);p['sources'].pop(C.cases()[0]['source_key']);invalid.append(('missing_source_definition',p))
        for profile,field in families:
            p=copy.deepcopy(base);metric(p)[profile].pop(field);invalid.append(('missing_cost_'+profile,p))
        p=copy.deepcopy(base);metric(p)['measurement_definition']['source_metadata_sha256']=C.digest('wrong skeleton');invalid.append(('swapped_source_hash',p))
        p=copy.deepcopy(base);metric(p)['target_sha256']=C.digest('wrong target');invalid.append(('paired_target_mismatch',p))
        p=copy.deepcopy(base)
        for track in C.TRACKS:metric(p,track,1)['target_sha256']=C.digest('all tracks agree on wrong seed-specific target')
        invalid.append(('cross_seed_target_mismatch',p))
        p=copy.deepcopy(base)
        for track in C.TRACKS:metric(p,track,1)['self_motion']['gesture_jerk/interior/left_arm']['target_energy']=26.0
        invalid.append(('cross_seed_GT_energy_mismatch',p))
        p=copy.deepcopy(base);p['records'][1]['packet']['origin']='prospective_capture';invalid.append(('mixed_evidence_origin',p))
        p=copy.deepcopy(base);metric(p)['measurement_definition']['statistics_sha256']=C.digest('different scales');invalid.append(('mismatched_normalization',p))
        p=copy.deepcopy(base);metric(p)['native173'][families[0][1]]=True;invalid.append(('boolean_metric_is_not_numeric_evidence',p))
        p=copy.deepcopy(base);p['structural_protection']='OLD_168_VALUES_EQUAL';invalid.append(('old_head_protection_claim_rejected',p))
        for name,p in invalid:evaluate(name,p,lambda r:None,incomplete=True)

        assert detail is not None
        consumer=Consumer(OUT)
        consumer.out.mkdir()
        packed=consumer.pack(detail)
        consumer.write(consumer.out/'index.json',packed)
        restored=consumer.unpack(consumer.read(consumer.out/'index.json'))
        counters['storage_roundtrips']+=1
        assert restored==detail
        assert sum(v['all_cost_differences']['length'] for v in packed['comparisons'].values())==8670
        assert sum(v['regressions']['length'] for v in packed['comparisons'].values())==2
        good=packed['comparisons']['B_vs_E9']['all_cost_differences']
        bad=copy.deepcopy(good);bad['parts']=bad['parts'][:-1]
        probes=[('omitted_cost_shard',bad)]
        bad=copy.deepcopy(good);bad['parts']=bad['parts']+[bad['parts'][0]];probes.append(('duplicated_cost_shard',bad))
        corrupt=consumer.write(consumer.out/'tampered_part.json',[dict(invented_corruption=True)])
        bad=copy.deepcopy(good);bad['parts'][0]=dict(corrupt,sha256=good['parts'][0]['sha256']);probes.append(('tampered_shard_binding',bad))
        for name,bad in probes:
            stopped=False
            try:consumer.unpack(bad)
            except (ValueError,TypeError,KeyError):stopped=True
            assert stopped,name
            counters['storage_negative_checks']+=1
        save('storage_readback_v1.json',dict(status='PASS_SYNTHETIC_LOSSLESS_STORAGE_ONLY',
            decision_origin=detail['evidence_origin'],decision_status=detail['status'],cost_rows=8670,
            regression_rows=2,benefit_checks=15,roundtrip_exact=True,
            negative_cases=[name for name,_ in probes],consumer_collect_called=False,consumer_run_called=False,
            consumer_input_bytes=consumer.input_bytes,consumer_output_bytes=consumer.output_bytes))
        for row in frozen:assert binding(row['path'])=={k:row[k] for k in ('path','bytes','sha256')}
        check()
        files=[p for p in OUT.rglob('*') if p.is_file()]
        assert sum(p.stat().st_size for p in files)<MAX_OUTPUT
        assert all(p.stat().st_size<=1<<20 for p in files)
        assert counters['research_payload_read_attempts']==0
        assert len(outcomes)==counters['evaluate_calls']==28
        save('result_v1.json',dict(status='PASS_NEW_SYNTHETIC_JSON_SEMANTICS_ONLY',origin='synthetic_fixture',
            cases=len(outcomes),cases_passed=len(outcomes),actual=counters,
            elapsed_seconds=time.monotonic()-started,peak_RSS_bytes=process.memory_info().peak_wset,
            output_bytes_before_result=sum(p.stat().st_size for p in files),
            source_and_prior_evidence_unchanged=True,real_quality_evaluated=False,
            full_consumer_collection_or_subprocess_verified=False,
            model_or_training_run_authorized=False,automatic_retry=False,queue_created=False,
            synthetic_source_metadata_not_real_geometry=True))
        print(json.dumps(dict(status='PASS_NEW_SYNTHETIC_JSON_SEMANTICS_ONLY',cases=len(outcomes),actual=counters)))
    except BaseException as exc:
        save('STOP_REQUESTED',dict(status='STOP_NO_AUTOMATIC_RETRY',error=type(exc).__name__+': '+str(exc),
            completed_cases=len(outcomes),actual=counters,training_authorized=False,queue_created=False),terminal=True)
        raise


if __name__=='__main__':
    main()
