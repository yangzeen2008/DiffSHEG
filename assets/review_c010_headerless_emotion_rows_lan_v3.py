"""Interpret only the6 preserved self-describing rows; no CSV/payload replay."""
import ctypes,hashlib,json,math,os,socket,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'logs/c010_original_emotion_annotation_CPU_20261109_v3'
RUN=R/'logs/c010_original_emotion_annotation_real_LAN_20261109_once_v3'
def read(p):return json.loads(p.read_text('utf-8'))
def sha(b):return hashlib.sha256(b).hexdigest()
def save(n,o):
    b=json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False).encode();assert len(b)<256<<10
    with (RUN/n).open('xb') as f:f.write(b)
def main():
    u=ctypes.create_unicode_buffer(256);n=ctypes.c_ulong(256);assert ctypes.windll.advapi32.GetUserNameW(u,ctypes.byref(n))
    assert socket.gethostname()=='WIN-V3J7UIJ7742' and u.value=='Administrator'
    plan=read(P/'plan.json');auth=read(P/'start_AUTHORIZED.json');assert auth['plan_sha256']==sha((P/'plan.json').read_bytes()) and auth['fresh_research_seconds']==30
    assert not RUN.exists();RUN.mkdir()
    import psutil
    me=psutil.Process();save('claim.json',dict(nonce=plan['nonce'],identity=dict(pid=me.pid,create_time=me.create_time())))
    began=time.monotonic();old=[];out=[];count=0
    try:
        for name,b in plan['input_bindings'].items():
            q=P/name;raw=q.read_bytes();assert len(raw)==b['bytes'] and sha(raw)==b['sha256'];old.append((q,raw))
        prior=read(P/'prior_plan.json');rows=read(P/'prior_rows.json');assert len(rows)==21
        for x in rows:
            assert time.monotonic()-began<8 and me.memory_info().rss<256<<20
            item=dict(x)
            if x['status']=='MISSING_ORIGINAL_CSV':out.append(item);continue
            assert x['status']=='SCHEMA_UNSUPPORTED' and x['raw_rows']==[] and len(x['fields'])==5
            label,start,end,duration,code=x['fields'];start,end,duration,code=map(float,(start,end,duration,code))
            assert all(math.isfinite(v) for v in (start,end,duration,code)) and 0<=start<end and abs((end-start)-duration)<1e-6 and code==int(code) and 0<=code<=7
            code=int(code);category=prior['classes'][code];allowed={f'{code:02d}_{category}'}
            if code==0:allowed.add('00_netural')
            assert label in allowed,'Text class and numeric class disagree'
            meta=prior['recording_metadata'][x['recording']];full=start<=1e-6 and end+1e-6>=meta['aligned_duration_seconds']
            item.update(status='SELF_CONSISTENT_HEADERLESS_LOCAL_RECORD',schema='class_text,start,end,duration,class_id',original_first_row=x['fields'],
                observed_class_id=code,observed_class=category,start=start,end=end,duration=duration,aligned_duration_seconds=meta['aligned_duration_seconds'],covers_aligned_recording=full,
                matches_filename_declared_affect=category==meta['declared_affect'],actual_affect=(category if full else 'UNKNOWN'),
                evidence_scope='One homogeneous local annotation row,matching text/code/duration;not independent original-export lineage or framewise time registration.')
            out.append(item);count+=1
        assert count==6
        for q,raw in old:assert q.read_bytes()==raw
        save('all_21_reinterpreted_annotation_support_rows.json',out)
        known=[x for x in out if x['actual_affect']!='UNKNOWN'];ev=set(prior['evaluation_recordings']);te=set(prior['predictor_test_recordings'])
        save('result.json',dict(status='COMPLETE_SIX_LOCAL_HEADERLESS_RECORDS_REVIEW_15_MISSING',
            records_reinterpreted=6,new_CSV_reads=0,new_model_array_fit_metric_calls=0,
            consistent_class_text_code_duration=6,covers_aligned_recording=sum(x.get('covers_aligned_recording',False) for x in out),
            known_local_annotation_support=len(known),filename_conflicts=[x['recording'] for x in known if not x['matches_filename_declared_affect']],
            known_FM_recordings=[x['recording'] for x in known if x['recording'] in ev],known_predictor_recordings=[x['recording'] for x in known if x['recording'] in te],
            missing=[x['recording'] for x in out if x['status']=='MISSING_ORIGINAL_CSV'],
            all21_or_full4speaker_actual_affect_support_certified=False,full_panel_affect_disjointness_certified=False,
            original_export_lineage='NOT_INDEPENDENTLY_CERTIFIED',comparability='REJECT_CURRENT_CROSS_SPEAKER_OR_EMOTION_CAUSAL_COMPARISON_ON_THIS_ANNOTATION_SET',
            elapsed_seconds=time.monotonic()-began))
        files=[]
        for q in sorted(RUN.iterdir()):
            raw=q.read_bytes();files.append(dict(path=str(q),bytes=len(raw),sha256=sha(raw)))
        save('output_manifest.json',dict(files=files));print(json.dumps(dict(status='COMPLETE',reinterpreted=count,known=len(known))),flush=True)
    except BaseException as e:
        save('STOP.json',dict(status='STOP_HEADERLESS_RECORD_REVIEW',error=repr(e),records_reinterpreted=count));raise
if __name__=='__main__':main()
