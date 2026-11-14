"""Describe supplied developer feedback; never classify preference as accuracy."""
from pathlib import Path
import argparse,hashlib,json

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'logs/c010_coordination_developer_20261022'
CHOICES=('A','B','tie','cannot_judge')
REASONS=('no_clear_cue','display','audio','task','other')

def score(payload,plan,manifest):
    assert payload.get('package_id')==manifest['package_id']=='c010-coordination-developer-v1'
    assert payload.get('version')==1 and payload.get('mode')=='developer_feedback'
    assert payload.get('protocol_sha256')==manifest['protocol_sha256']
    assert isinstance(payload.get('session_id'),str) and 0<len(payload['session_id'])<=200
    public={t['trial_id']:t for t in manifest['trials']};private={t['trial_id']:t for t in plan['private_trials']}
    assert len(public)==len(private)==12 and public.keys()==private.keys()
    responses=payload.get('responses');assert isinstance(responses,list)
    known={};technical=[]
    observations=payload.get('technical_observations',[]);assert isinstance(observations,list)
    flags={}
    for o in observations:
        assert isinstance(o,dict) and o.get('trial_id') in public and o['trial_id'] not in flags
        assert type(o.get('media_errors')) is int and o['media_errors']>0
        flags[o['trial_id']]=o['media_errors']
    # Apply schema and technical validity before accessing original-side mapping.
    for r in responses:
        assert isinstance(r,dict) and r.get('trial_id') in public and r['trial_id'] not in known
        assert r.get('media_sha256')==public[r['trial_id']]['sha256'] and r.get('choice') in CHOICES
        assert type(r.get('full_playbacks')) is int and 1<=r['full_playbacks']<=3
        assert type(r.get('media_errors')) is int and r['media_errors']>=0
        assert isinstance(r.get('display_issue'),str) and len(r['display_issue'])<=500
        reason=r.get('cannot_judge_reason')
        assert (r['choice']=='cannot_judge' and reason in REASONS) or (r['choice']!='cannot_judge' and reason is None)
        problems=[]
        if r['media_errors'] or r['trial_id'] in flags:problems.append('reported_media_error')
        if r['display_issue'].strip() or reason in ('display','audio'):problems.append('unresolved_selfreported_display_or_audio_issue')
        known[r['trial_id']]=dict(response=r,valid=not problems)
        if problems:technical.append(dict(trial_id=r['trial_id'],reasons=problems))
    valid={tid:x['response'] for tid,x in known.items() if x['valid']}
    sources=[]
    for si in range(6):
        subset=[t for t in private.values() if t['source_index']==si];assert len(subset)==2 and {t['anchor'] for t in subset}=={1,2}
        rr=[(t,valid[t['trial_id']]) for t in subset if t['trial_id'] in valid]
        counts=dict(original=0,swapped=0,tie=0,cannot_judge=0);values=[]
        for t,r in rr:
            if r['choice']=='cannot_judge':counts['cannot_judge']+=1
            elif r['choice']=='tie':counts['tie']+=1;values.append(0)
            elif r['choice']==t['original_side']:counts['original']+=1;values.append(1)
            else:counts['swapped']+=1;values.append(-1)
        sources.append(dict(source_index=si,speaker=subset[0]['speaker'],expected=2,submitted=sum(t['trial_id'] in known for t in subset),technical_valid=len(rr),choice_counts=counts,cannot_judge_rate=counts['cannot_judge']/len(rr) if rr else None,preference_two_anchor_mean=sum(values)/2 if len(values)==2 else None))
    speakers=[]
    for speaker in range(4):
        ss=[s for s in sources if s['speaker']==speaker];values=[s['preference_two_anchor_mean'] for s in ss]
        speakers.append(dict(speaker=speaker,source_count=len(ss),preference_mean=sum(values)/len(values) if all(x is not None for x in values) else None))
    means=[s['preference_mean'] for s in speakers]
    return dict(status='NO_SUPPLIED_CHOICES' if not known else 'DEVELOPER_FEEDBACK_DESCRIBED',mode='developer_feedback',submitted=len(known),expected=12,missing=12-len(known),technical_valid=len(valid),technical_invalid=technical,unanswered_technical_observations=[dict(trial_id=tid,media_errors=n) for tid,n in flags.items() if tid not in known],raw_choice_counts={c:sum(x['response']['choice']==c for x in known.values()) for c in CHOICES},cannot_judge_reasons={c:sum(r.get('cannot_judge_reason')==c for r in valid.values()) for c in REASONS},sources=sources,speakers=speakers,speaker_equal_preference=sum(means)/4 if all(x is not None for x in means) else None,independent_participant_data=False,quality_or_coordination_accepted=False,interpretation='Single supplied developer-feedback session. Original/swapped is a descriptive preference direction, not a correct answer. Missing/cannot-judge is never imputed as tie. Playback logs are self-reported client data, not independent browser certification. No efficacy, significance, novelty or training-admission claim.')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('responses',type=Path);parser.add_argument('--package-root',type=Path,default=DEFAULT);parser.add_argument('--output',type=Path);args=parser.parse_args()
    planpath=args.package_root/'execution_plan_v1.json';manifest=json.loads((args.package_root/'public/trials.json').read_text('utf8'))
    assert hashlib.sha256(planpath.read_bytes()).hexdigest()==manifest['protocol_sha256']
    result=score(json.loads(args.responses.read_text('utf-8-sig')),json.loads(planpath.read_text('utf8')),manifest)
    if args.output:
        with args.output.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))

if __name__=='__main__':main()
