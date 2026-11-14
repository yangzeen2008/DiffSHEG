"""Prospective v2 contract: preserve movement criticism, fail missing evidence closed."""
from pathlib import Path
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('coordination_v2',ROOT/'assets/score_c010_coordination_developer_v2.py')
scoremod=importlib.util.module_from_spec(spec);spec.loader.exec_module(scoremod)
PACKAGE_ROOT=ROOT/'logs/c010_coordination_developer_v2_20261024'
PLAN,MANIFEST=scoremod.load_package(PACKAGE_ROOT)


def blank(): return dict(kinds=[],notes='',side='unspecified',at_seconds=None)
def fixture(count=12):
    payload=dict(package_id=MANIFEST['package_id'],version=2,mode='developer_feedback',protocol_sha256=MANIFEST['protocol_sha256'],
                 session_id='SYNTHETIC_TEST',data_origin='synthetic_test',responses=[],client_observations=[])
    for t in MANIFEST['trials'][:count]:
        payload['responses'].append(dict(trial_id=t['trial_id'],media_sha256=t['sha256'],choice='tie',cannot_judge_reason=None,
            full_playbacks=1,media_errors=0,technical_issue=blank(),motion_quality_observations=blank()))
        payload['client_observations'].append(dict(trial_id=t['trial_id'],full_playbacks=1,media_errors=0,invalid_attempts=0))
    return payload


class V2Contract(unittest.TestCase):
    def score(self,p): return scoremod.score(p,PLAN,MANIFEST)
    def rejects(self,p):
        with self.assertRaises(scoremod.InvalidResponse): self.score(p)

    def test_empty_has_no_choices_or_imputed_preference(self):
        r=self.score(fixture(0));self.assertEqual((r['submitted'],r['missing']),(0,12));self.assertIsNone(r['speaker_equal_preference'])
        self.assertFalse(r['quality_or_coordination_accepted'])

    def test_jitter_and_jump_notes_do_not_remove_valid_preference(self):
        p=fixture();p['responses'][0]['motion_quality_observations']=dict(kinds=['jitter','jump'],notes='B有跳变，ab都抖',side='both',at_seconds=2.7)
        r=self.score(p);self.assertEqual(r['technical_valid'],12);self.assertEqual(r['valid_preference_counts']['tie'],12)
        self.assertEqual(r['motion_kind_counts']['jitter'],1);self.assertTrue(r['motion_quality_observations'][0]['retained_in_preference'])

    def test_explicit_technical_issue_flags_choice_but_retains_raw_and_motion(self):
        p=fixture();row=p['responses'][0];row['choice']='A';row['technical_issue']=dict(kinds=['audio'],notes='无声音',side='both',at_seconds=None)
        row['motion_quality_observations']=dict(kinds=['jump'],notes='',side='B',at_seconds=1)
        r=self.score(p);self.assertEqual(r['technical_valid'],11);self.assertEqual(r['raw_choice_counts']['A'],1)
        self.assertIsNone(r['speaker_equal_preference']);self.assertFalse(r['motion_quality_observations'][0]['retained_in_preference'])

    def test_load_failure_can_record_inability_with_zero_completed_playbacks(self):
        p=fixture(1);p['responses'][0].update(choice='cannot_judge',cannot_judge_reason='technical',full_playbacks=0,media_errors=1)
        p['client_observations'][0].update(full_playbacks=0,media_errors=1)
        r=self.score(p);self.assertEqual((r['submitted'],r['technical_valid']),(1,0));self.assertEqual(r['raw_choice_counts']['cannot_judge'],1)

    def test_nontechnical_cannot_judge_keeps_denominator_not_tie(self):
        p=fixture();p['responses'][0].update(choice='cannot_judge',cannot_judge_reason='no_clear_cue')
        r=self.score(p);self.assertEqual(r['technical_valid'],12);self.assertEqual(r['valid_preference_counts']['cannot_judge'],1)
        self.assertEqual(r['valid_preference_counts']['tie'],11);self.assertIsNone(r['speaker_equal_preference'])

    def test_missing_anchor_never_completes_source_or_speaker(self):
        r=self.score(fixture(11));self.assertEqual(r['missing'],1);self.assertIsNone(r['speaker_equal_preference'])
        self.assertEqual(sum(s['preference_two_anchor_mean'] is None for s in r['sources']),1)

    def test_source_then_speaker_weighting_not_pooled_question_count(self):
        p=fixture();private={t['trial_id']:t for t in PLAN['private_trials']}
        for row in p['responses']:
            t=private[row['trial_id']];row['choice']=t['original_side'] if t['speaker']==0 else ('B' if t['original_side']=='A' else 'A')
        self.assertEqual(self.score(p)['speaker_equal_preference'],-.5)

    def test_late_client_error_cannot_be_hidden_by_previously_saved_answer(self):
        p=fixture();p['client_observations'][0]['media_errors']=1
        self.assertEqual(self.score(p)['technical_valid'],11)

    def test_unanswered_failed_trial_is_preserved_without_creating_choice(self):
        p=fixture(0);p['client_observations']=[dict(trial_id=MANIFEST['trials'][0]['trial_id'],full_playbacks=0,media_errors=2,invalid_attempts=1)]
        r=self.score(p);self.assertEqual(r['submitted'],0);self.assertEqual(len(r['unanswered_client_observations']),1)

    def test_v1_payload_rejected_no_automatic_migration(self):
        p=fixture();p.update(version=1,package_id='c010-coordination-developer-v1');self.rejects(p)
        p=fixture();p['responses'][0]['display_issue']='都抖';self.rejects(p)

    def test_duplicate_unknown_media_protocol_and_version_rejected(self):
        mutations=[lambda p:p['responses'].append(copy.deepcopy(p['responses'][0])),lambda p:p['responses'][0].update(trial_id='UNKNOWN'),
                   lambda p:p['responses'][0].update(media_sha256='0'*64),lambda p:p.update(protocol_sha256='0'*64),lambda p:p.update(version=True)]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                p=fixture();mutate(p);self.rejects(p)

    def test_counts_and_consistency_fail_closed(self):
        mutations=[lambda p:p['responses'][0].update(full_playbacks=True),lambda p:p['client_observations'][0].update(full_playbacks=4),
                   lambda p:p['client_observations'][0].update(media_errors=-1),lambda p:p.update(client_observations=[]),
                   lambda p:p['responses'][0].update(media_errors=1),lambda p:p['client_observations'].append(copy.deepcopy(p['client_observations'][0]))]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                p=fixture();mutate(p);self.rejects(p)

    def test_cannot_judge_and_incomplete_playback_require_evidence(self):
        for choice,reason,playbacks in [('cannot_judge',None,1),('A','technical',1),('cannot_judge','technical',1),('A',None,0),('cannot_judge','no_clear_cue',0)]:
            p=fixture();p['responses'][0].update(choice=choice,cannot_judge_reason=reason,full_playbacks=playbacks)
            p['client_observations'][0]['full_playbacks']=playbacks;self.rejects(p)

    def test_observation_types_time_side_notes_and_duplicates(self):
        for changes in [dict(kinds=['other'],at_seconds=float('nan')),dict(kinds=['other'],at_seconds=4.1),dict(kinds=['other'],at_seconds=True),
                        dict(kinds=['unknown']),dict(kinds=['jitter','jitter']),dict(notes='文字必须明确分类'),dict(kinds=['jitter'],side='C'),dict(kinds=['jitter'],notes='x'*501)]:
            p=fixture();p['responses'][0]['motion_quality_observations'].update(changes);self.rejects(p)

    def test_motion_text_is_never_keyword_classified_as_technical(self):
        p=fixture();p['responses'][0]['motion_quality_observations']=dict(kinds=['other'],notes='显示错误、声音问题？这是用户动作备注，不自动解读',side='unspecified',at_seconds=None)
        self.assertEqual(self.score(p)['technical_valid'],12)

    def test_synthetic_never_becomes_human_efficacy_or_browser_evidence(self):
        r=self.score(fixture());self.assertEqual(r['status'],'SYNTHETIC_TEST_ONLY');self.assertEqual(r['human_responses_added'],0)
        self.assertFalse(r['independent_browser_acceptance']);self.assertFalse(r['independent_participant_data'])

    def test_cli_roundtrip_and_exclusive_output(self):
        with tempfile.TemporaryDirectory(prefix='c010_v2_') as temp:
            p=Path(temp)/'synthetic.json';output=Path(temp)/'synthetic-score.json';p.write_text(json.dumps(fixture(),ensure_ascii=False),encoding='utf8')
            cmd=[sys.executable,'-B','-X','utf8',str(ROOT/'assets/score_c010_coordination_developer_v2.py'),str(p),'--output',str(output)]
            a=subprocess.run(cmd,capture_output=True,text=True,encoding='utf8');self.assertEqual(a.returncode,0,a.stderr)
            old=output.read_bytes();b=subprocess.run(cmd,capture_output=True);self.assertNotEqual(b.returncode,0);self.assertEqual(output.read_bytes(),old)
            self.assertEqual(json.loads(old)['technical_valid'],12)


if __name__=='__main__': unittest.main(verbosity=2)
