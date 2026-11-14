# -*- coding: utf-8 -*-
"""Score only supplied response files, with separate same/different clip/speaker rates."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MAPPING=ROOT/'logs/c010_E9_six_source_fixed_gesture_20261021/next_CPU_neutral_readability_package_plan_v1.json'
def score(payload,mapping):
    assert payload.get('package_id')=='c010-readability-local-v1' and payload.get('version')==1,'Wrong package'
    trials=mapping['private_trials'];byid={t['trial_id']:t for t in trials};responses=payload.get('responses')
    assert isinstance(responses,list),'responses must be a list'
    known={}
    for r in responses:
        assert isinstance(r,dict) and r.get('trial_id') in byid,'Unknown trial'
        assert r['trial_id'] not in known,'Duplicate trial'
        assert r.get('choice') in ('same','different','unable'),'Invalid choice'
        c=r.get('confidence');assert c is None or type(c) is int and 1<=c<=5,'Invalid confidence'
        assert isinstance(r.get('display_issue',''),str) and len(r.get('display_issue',''))<=500
        known[r['trial_id']]=r
    if not responses:return dict(status='NO_HUMAN_RESPONSES',human_responses=0,expected_trials=len(trials),scores=None,human_readability_or_coordination_accepted=False)
    complete=len(known)==len(trials);clips=[]
    for si in range(6):
        group=[t for t in trials if t['source_index']==si];clip=dict(source_index=si,speaker=group[0]['speaker'],conditions={})
        for condition in ('same','different'):
            subset=[t for t in group if t['private_answer']==condition];assert len(subset)==2
            rr=[known[t['trial_id']] for t in subset if t['trial_id'] in known]
            correct=sum(r['choice']==condition for r in rr);unable=sum(r['choice']=='unable' for r in rr);answered=len(rr)-unable
            clip['conditions'][condition]=dict(expected=2,received=len(rr),correct=correct,unable=unable,missing=2-len(rr),
                strict_correct_rate=correct/2 if complete else None,answered_only_secondary_rate=correct/answered if answered else None,answered_coverage=answered/2)
        clips.append(clip)
    speakers=[]
    for speaker in range(4):
        subset=[c for c in clips if c['speaker']==speaker]
        speakers.append(dict(speaker=speaker,clip_count=len(subset),strict_correct_rates={condition:sum(c['conditions'][condition]['strict_correct_rate'] for c in subset)/len(subset) if complete else None for condition in ('same','different')}))
    return dict(status='COMPLETE_SUPPLIED_RESPONSE_FILE_SCORED' if complete else 'INCOMPLETE_RESPONSE_FILE_NO_PRIMARY_RATES',human_responses=len(known),expected_trials=len(trials),
        clip_counts=clips,speaker_equal_strict_correct_rates={condition:sum(s['strict_correct_rates'][condition] for s in speakers)/4 if complete else None for condition in ('same','different')},
        speakers=speakers,unable_total=sum(r['choice']=='unable' for r in known.values()),missing_total=len(trials)-len(known),
        interpretation='Same/different strict recognition rates include unable as non-correct; answered-only rates are secondary. A response file is one repeated-measures session, not 24 independent source clips. No significance or coordination claim.',
        human_readability_or_coordination_accepted=False)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('response_file',type=Path);ap.add_argument('--mapping',type=Path,default=MAPPING);ap.add_argument('--output',type=Path);args=ap.parse_args()
    result=score(json.loads(args.response_file.read_text('utf8')),json.loads(args.mapping.read_text('utf8')))
    if args.output:
        with args.output.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=='__main__':main()
