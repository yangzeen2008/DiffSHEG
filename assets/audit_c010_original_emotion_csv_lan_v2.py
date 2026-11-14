"""Bounded standard-library-only annotation audit, authorized LAN only."""
import csv,ctypes,hashlib,io,json,math,os,socket,time
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'logs/c010_original_emotion_annotation_CPU_20261109_v2'
RUN=R/'logs/c010_original_emotion_annotation_real_LAN_20261109_once_v2'
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text('utf-8'))
def save(n,o):
    b=json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False).encode();assert len(b)<256<<10
    q=RUN/n;t=RUN/(n+'.partial');assert not q.exists()
    with t.open('xb') as f:f.write(b)
    os.rename(t,q)

def main():
    user=ctypes.create_unicode_buffer(256);size=ctypes.c_ulong(256)
    assert ctypes.windll.advapi32.GetUserNameW(user,ctypes.byref(size))
    assert socket.gethostname()=='WIN-V3J7UIJ7742' and user.value=='Administrator'
    plan=read(P/'plan.json');auth=read(P/'start_AUTHORIZED.json')
    assert auth['plan_sha256']==sha((P/'plan.json').read_bytes()) and auth['fresh_research_seconds']==60
    assert not RUN.exists();RUN.mkdir()
    import psutil
    me=psutil.Process();save('claim.json',dict(nonce=plan['nonce'],identity=dict(pid=me.pid,create_time=me.create_time())))
    began=time.monotonic();counts=dict(csv_files_parsed=0,csv_rows=0,csv_payload_bytes_read=0);rows=[]
    def check():
        assert time.monotonic()-began<15 and me.memory_info().rss<256<<20
        assert counts['csv_rows']<=200000 and counts['csv_payload_bytes_read']<=4<<20
    def guard(event,args):
        if event in ('subprocess.Popen','os.system','socket.connect','socket.bind'):raise RuntimeError('No process/network in CSV role')
        if event=='import' and args[0].split('.')[0] in ('numpy','torch','scipy','lmdb','models','trainers'):raise RuntimeError('No numerical/model dependency')
    import sys
    sys.addaudithook(guard)
    try:
        assert len(plan['recordings'])==21 and len(plan['files'])<=21
        filemap={x['recording']:x for x in plan['files']};assert len(filemap)==len(plan['files'])
        for name in plan['recordings']:
            check();meta=plan['recording_metadata'][name]
            if name not in filemap:
                rows.append(dict(recording=name,status='MISSING_ORIGINAL_CSV',declared_affect=meta['declared_affect'],actual_affect='UNKNOWN'));continue
            b=filemap[name];q=Path(b['remote_path']);assert q.parent==P/'inputs' and q.name==name+'.csv'
            raw=q.read_bytes();counts['csv_payload_bytes_read']+=len(raw)
            assert len(raw)==b['bytes']<=128<<10 and sha(raw)==b['sha256']
            reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig'),newline=''))
            fields=reader.fieldnames;records=list(reader);counts['csv_rows']+=len(records);counts['csv_files_parsed']+=1;check()
            item=dict(recording=name,status='SCHEMA_UNSUPPORTED',fields=fields,raw_rows=records,source_sha256=b['sha256'],source_local_stat=b['local_stat'],declared_affect=meta['declared_affect'],actual_affect='UNKNOWN')
            accepted=(['start','end','score'],['start','end','emotion'],['start','end','emo'])
            if fields in accepted and records:
                spans=[]
                for row in records:
                    assert set(row)==set(fields)
                    start,end,label=map(float,[row[fields[0]],row[fields[1]],row[fields[2]]])
                    assert all(math.isfinite(v) for v in (start,end,label)) and 0<=start<end and label==int(label) and 0<=label<=7
                    spans.append(dict(start=start,end=end,label=int(label)))
                ordered=sorted(spans,key=lambda x:x['start']);end=0.0;no_gaps=True;no_overlap=True
                for span in ordered:
                    if span['start']>end+1e-6:no_gaps=False
                    if span['start']<end-1e-6:no_overlap=False
                    end=max(end,span['end'])
                labels=sorted({x['label'] for x in spans});duration=meta['aligned_duration_seconds']
                full=(ordered[0]['start']<=1e-6 and end+1e-6>=duration and no_gaps and no_overlap)
                item.update(status='VALID_LOCAL_CSV_FIELDS',parsed_spans=spans,labels=labels,coverage_end=end,aligned_duration_seconds=duration,
                    covers_aligned_recording=full,recording_homogeneous=len(labels)==1,official_class_interpretation_assumed='BEAT README CSV0..7 convention;local-file acquisition lineage not independently certified')
                if full and len(labels)==1:
                    label=plan['classes'][labels[0]];item.update(actual_affect=label,matches_filename_declared_affect=label==meta['declared_affect'])
            reread=q.read_bytes();counts['csv_payload_bytes_read']+=len(reread);assert reread==raw
            rows.append(item)
        assert counts['csv_files_parsed']==len(plan['files']) and counts['csv_rows']<=200000
        check();save('all_21_annotation_support_rows.json',rows)
        known=[x for x in rows if x['actual_affect']!='UNKNOWN'];missing=[x['recording'] for x in rows if x['status']=='MISSING_ORIGINAL_CSV']
        mismatch=[x['recording'] for x in known if not x['matches_filename_declared_affect']]
        evalnames=set(plan['evaluation_recordings']);prednames=set(plan['predictor_test_recordings'])
        es={x['actual_affect'] for x in known if x['recording'] in evalnames};ts={x['actual_affect'] for x in known if x['recording'] in prednames}
        save('result.json',dict(status='COMPLETE_BOUNDED_AVAILABLE_ANNOTATION_AUDIT_NOT_CAUSAL_CERTIFICATION',counts=counts,available_files=len(plan['files']),missing_recordings=missing,
            known_under_local_CSV_convention=len(known),filename_conflicts=mismatch,known_evaluation_categories=sorted(es),known_predictor_categories=sorted(ts),
            all21_frame_label_support_certified=len(known)==21,full_panel_affect_disjointness_certified=False,
            comparability='NOT_ESTABLISHED:missing speakers/records and no matched speech realization/time or causal intervention',
            local_CSV_original_acquisition_lineage='NOT_INDEPENDENTLY_CERTIFIED',elapsed_seconds=time.monotonic()-began,
            numerical_arrays_models_fits_physical_Q=0,new_training_or_conditioning_admission=False))
        files=[]
        for q in sorted(RUN.iterdir()):
            if q.is_file():
                b=q.read_bytes();files.append(dict(path=str(q),bytes=len(b),sha256=sha(b)))
        save('output_manifest.json',dict(files=files));assert sum(q.stat().st_size for q in RUN.iterdir() if q.is_file())<1<<20
        print(json.dumps(dict(status='COMPLETE',counts=counts,known=len(known),filename_conflicts=mismatch)),flush=True)
    except BaseException as e:
        save('STOP.json',dict(status='STOP_ANNOTATION_AUDIT',error=repr(e),counts=counts,elapsed_seconds=time.monotonic()-began));raise

if __name__=='__main__':main()
