"""One complete pinned CSV transfer/audit/identity-readback, no local CSV parsing."""
import ast,base64,hashlib,importlib.util,json,secrets,subprocess,time
from pathlib import Path
import psutil
R=Path(__file__).resolve().parents[1];P=R/'logs/c010_original_emotion_annotation_CPU_20261109_v2'
LOC=R/'logs/c010_original_emotion_annotation_CPU_20261109_v1'
BASE='F:/study/DiffSHEG';RP=BASE+'/logs/'+P.name;RUN=BASE+'/logs/c010_original_emotion_annotation_real_LAN_20261109_once_v2';WORK=BASE+'/.lan-runtime/original_emotion_csv_v2'
ENTRY='assets/audit_c010_original_emotion_csv_lan_v2.py'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def bind(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def save(n,o):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(o,f,indent=2,allow_nan=False)
def module(name,relative):
    s=importlib.util.spec_from_file_location(name,R/relative);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
    prep=time.monotonic();assert not P.exists();loc=read(LOC/'locator_result.json');scope=read(LOC/'locator_scope.json')
    P.mkdir();(P/'inputs').mkdir()
    compile(ast.parse((R/ENTRY).read_text('utf-8')),ENTRY,'exec')
    selected=read(R/'logs/c010_recording_memory_increment_design_JSON_20261109_v1/selected_48_clips_and_384_anchors.json')
    evalrows=read(R/'logs/c010_affect_support_causal_screen_JSON_20261109_v1/five_evaluation_sources.json')
    predrows=read(R/'logs/c010_affect_support_causal_screen_JSON_20261109_v1/predictor_key_support.json')
    valpath=R/'data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/val/temporal_alignment_manifest.json'
    prior=read(R/'logs/c010_window_selection_provenance_JSON_20261109_v1/source_and_metadata_bindings.json')
    assert bind(valpath)==next(b for b in prior['inputs'] if b['path']==str(valpath))
    durations={x['clip']:x['aligned_duration_seconds'] for x in read(valpath)['clips']}
    durations.update({x['metadata']['clip']:x['metadata']['aligned_duration_seconds'] for x in selected['clips']})
    metadata={x['recording']:dict(declared_affect=x['declared_affect'],aligned_duration_seconds=durations[x['recording']]) for x in evalrows+[x for x in predrows if x['split']=='test']}
    assert set(metadata)==set(scope['recordings'])
    files=[]
    for name,matches in loc['matches'].items():
        if not matches:continue
        assert len(matches)==1 and matches[0]['location']=='local_transfer_source_only'
        q=Path(matches[0]['path']);st=q.stat();raw=q.read_bytes() # Opaque transfer, not CSV decode.
        assert st.st_size==len(raw)==matches[0]['bytes']<=128<<10
        dest=P/'inputs'/(name+'.csv');dest.write_bytes(raw)
        files.append(dict(recording=name,original_path=str(q),remote_path=str(dest),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),local_stat=dict(size=st.st_size,mtime_ns=st.st_mtime_ns,ctime_ns=st.st_ctime_ns)))
    assert len(files)==6 and sum(x['bytes'] for x in files)<=2<<20
    source=module('annotation_watchdog_source_only','tools/lan-training-setup/Run-Recording-Memory-Increment-v6.py')
    ps=source.SCRIPT.replace('c010_recording_memory_increment_CPU_20261109_v6',P.name).replace('c010_recording_memory_increment_real_LAN_20261109_once_v6',RUN.rsplit('/',1)[1]).replace('recording_memory_increment_v6','original_emotion_csv_v2').replace('c010_recording_memory_predictor_lan_v6.py',Path(ENTRY).name)
    ps=ps.replace("[ValidateSet('worker','observer')]","[ValidateSet('worker')]")
    ps='\n'.join(line for line in ps.splitlines() if not line.lstrip().startswith("if($Mode -eq 'observer')"))
    ps=ps.replace('$limit=140','$limit=20').replace('4294967296L','268435456L').replace('8589934592L','536870912L').replace('33554432L','1048576L').replace('16777216L','262144L')
    (P/'supervise.ps1').write_bytes(ps.encode('utf-8-sig'))
    parse="$e=$null;$t=$null;[System.Management.Automation.Language.Parser]::ParseFile('"+str(P/'supervise.ps1')+"',[ref]$t,[ref]$e)|Out-Null;if($e.Count){throw ($e|Out-String)};Write-Output 'PARSE_OK'"
    checked=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-EncodedCommand',base64.b64encode(parse.encode('utf-16le')).decode()],capture_output=True,text=True,timeout=15)
    assert checked.returncode==0 and 'PARSE_OK' in checked.stdout,checked.stderr
    shared=read(R/'logs/c010_recording_memory_increment_CPU_20261109_v6/plan.json')['shared_storage_family_roots']
    for v in range(1,7):shared += [BASE+f'/logs/c010_recording_memory_increment_CPU_20261109_v{v}',BASE+f'/logs/c010_recording_memory_increment_real_LAN_20261109_once_v{v}',BASE+f'/.lan-runtime/recording_memory_increment_v{v}']
    shared += [RP]
    plan=dict(status='FROZEN_SIX_AVAILABLE_OF21_ANNOTATION_AUDIT',nonce=secrets.token_hex(24),recordings=scope['recordings'],files=files,
        recording_metadata=metadata,evaluation_recordings=[x['recording'] for x in evalrows],predictor_test_recordings=[x['recording'] for x in predrows if x['split']=='test'],
        classes=['neutral','happiness','anger','sadness','contempt','surprise','fear','disgust'],
        accepted_headers=[['start','end','score'],['start','end','emotion'],['start','end','emo']],unsupported_schema='Report unknown,never infer class from filename',
        local_acquisition_lineage='Dataset declared paths,byte identity only;not independently certified original export lineage.',
        shared_storage_family_roots=sorted(set(shared)),entry=bind(R/ENTRY),locator=bind(LOC/'locator_result.json'),
        limits=dict(research_continuous_seconds=60,worker_watchdog_seconds=20,rss=256<<20,tree_rss=512<<20,storage_family=32<<30,total_input_files_bytes=2<<20,single_csv=128<<10,total_rows=200000,output_plus_partial=1<<20,single_output=256<<10,prep_transfer_seconds=60),
        no_arrays_models_fits_physical_Q=True,automatic_retry=False,old_budget_reused=False)
    save('plan.json',plan);save('start_AUTHORIZED.json',dict(standing_autonomy_authorized=True,plan_sha256=bind(P/'plan.json')['sha256'],fresh_research_seconds=60,old_unused_budget_reused=False,CSV_standard_library_analysis_only=True))
    me=psutil.Process();state=dict(status='CLAIMED',controller=dict(pid=me.pid,create_time=me.create_time()),nonce=plan['nonce'],actual_csv_files_parsed_certified=None)
    par=me.parent()
    if par and Path(par.exe()).resolve()==(R/'.venv/Scripts/python.exe').resolve():state['controller_launcher']=dict(pid=par.pid,create_time=par.create_time())
    save('launch_claim.json',state)
    def progress():(P/'launch_state.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
    pin=module('annotation_original_pin','tools/lan-training-setup/Run-Checkpoint-Half-Switch-v2.py');client=pin.connect();start=None
    try:
        with client.open_sftp() as sf:
            sf.get_channel().settimeout(8)
            for remote in (RP,RUN,WORK,BASE+'/'+ENTRY):
                try:sf.lstat(remote)
                except FileNotFoundError:pass
                else:raise RuntimeError('Consumed/existing root;no restart '+remote)
            sf.mkdir(RP);sf.mkdir(RP+'/inputs');sf.mkdir(WORK)
            transfers=[(R/ENTRY,BASE+'/'+ENTRY),(P/'supervise.ps1',WORK+'/supervise.ps1')]+[(P/n,RP+'/'+n) for n in ('plan.json','start_AUTHORIZED.json')]+[(P/'inputs'/(x['recording']+'.csv'),RP+'/inputs/'+x['recording']+'.csv') for x in files]
            transfer_bindings=[]
            for q,remote in transfers:
                raw=q.read_bytes();assert len(raw)<1<<20
                with sf.open(remote,'wx') as f:f.write(raw)
                with sf.open(remote,'rb') as f:assert f.read((1<<20)+1)==raw
                transfer_bindings.append(dict(local=str(q),remote=remote,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
            assert time.monotonic()-prep<60
            state.update(status='RUNNING_BOUNDED_CSV_AUDIT',preparation_transfer_seconds=time.monotonic()-prep);progress();start=time.monotonic()
            def deadline():assert time.monotonic()-start<60,'Continuous60seconds including readback+exit'
            _,out,err=client.exec_command('powershell.exe -NoProfile -NonInteractive -ExecutionPolicy RemoteSigned -File "'+WORK+'/supervise.ps1" -Mode worker',timeout=8)
            ob=b'';eb=b''
            while not out.channel.exit_status_ready():
                deadline()
                while out.channel.recv_ready():ob+=out.channel.recv(65536)
                while out.channel.recv_stderr_ready():eb+=out.channel.recv_stderr(65536)
                assert len(ob)+len(eb)<1<<20;time.sleep(.1)
            ob+=out.read();eb+=err.read();code=out.channel.recv_exit_status();(P/'supervisor.stdout.bin').write_bytes(ob);(P/'supervisor.stderr.bin').write_bytes(eb)
            def get(remote,name):
                deadline()
                with sf.open(remote,'rb') as f:raw=f.read((256<<10)+1)
                assert len(raw)<256<<10
                with (P/name).open('xb') as f:f.write(raw)
                return json.loads(raw.decode('utf-8-sig')) if name.endswith('.json') else raw
            native=get(WORK+'/worker.native.json','native_exit.json');get(WORK+'/worker.stderr.txt','worker.stderr.txt');get(WORK+'/worker.stdout.txt','worker.stdout.txt')
            if code!=0:
                try:stop=get(RUN+'/STOP.json','remote_STOP.json');state['actual_csv_files_parsed_certified']=stop['counts']['csv_files_parsed']
                except FileNotFoundError:pass
                raise RuntimeError('Preserved actual CSV STOP;no retry')
            result=get(RUN+'/result.json','result.json');rows=get(RUN+'/all_21_annotation_support_rows.json','all_21_annotation_support_rows.json');manifest=get(RUN+'/output_manifest.json','output_manifest.json')
            assert native['native_exit']==0 and native['stop_reason'] is None and result['counts']['csv_files_parsed']==6
            for b in manifest['files']:
                name=Path(b['path']).name
                if (P/name).exists():raw=(P/name).read_bytes()
                else:raw=get(b['path'].replace('\\','/'),name);raw=(P/name).read_bytes()
                assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']
            for b in transfer_bindings:
                with sf.open(b['remote'],'rb') as f:raw=f.read((1<<20)+1)
                assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']
            for b in files:assert bind(Path(b['original_path']))['sha256']==b['sha256']
            ids=[native[k] for k in ('role_identity','launcher_identity','supervisor_identity')];assert all(x is not None for x in ids)
            checks=';'.join('$rows+=@{pid='+str(x['pid'])+';ct='+repr(x['create_time'])+'}' for x in ids)
            ps="$ErrorActionPreference='Stop';$rows=@();"+checks+";$checks=@();foreach($r in $rows){$p=Get-Process -Id $r.pid -ErrorAction SilentlyContinue;$alive=$false;if($p){$ct=[double]($p.StartTime.ToUniversalTime().Ticks-621355968000000000)/10000000.0;$alive=[math]::Abs($ct-$r.ct)-lt .0001};if($alive){throw 'Still alive'};$checks+=@{pid=$r.pid;create_time=$r.ct;matching_identity_alive=$alive}};$self=[Diagnostics.Process]::GetCurrentProcess();@{checks=$checks;query_identity=@{pid=$PID;create_time=[double]($self.StartTime.ToUniversalTime().Ticks-621355968000000000)/10000000.0}}|ConvertTo-Json -Depth 5 -Compress"
            deadline();_,out,err=client.exec_command('powershell.exe -NoProfile -NonInteractive -EncodedCommand '+base64.b64encode(ps.encode('utf-16le')).decode(),timeout=8)
            raw=out.read();er=err.read();qcode=out.channel.recv_exit_status();assert qcode==0,er;exits=json.loads(raw.decode('utf-8-sig'));deadline()
            save('independent_byte_and_identity_proof.json',dict(status='COMPLETE_BYTE_READBACK_AND_IDENTIFIED_EXITS',transfer_bindings=transfer_bindings,native=native,exits=exits,query_native_exit=qcode,continuous_research_seconds=time.monotonic()-start,limit_seconds=60,CSV_array_or_model_imports=0))
            state.update(status='COMPLETE_AVAILABLE_CSV_AUDIT_READBACK',actual_csv_files_parsed_certified=6,continuous_research_seconds=time.monotonic()-start);progress()
    except BaseException as e:
        state.update(status='STOP',error=repr(e),continuous_research_seconds=(time.monotonic()-start if start is not None else None));progress();raise
    finally:client.close()
    print(json.dumps(dict(status=state['status'],available=result['available_files'],missing=len(result['missing_recordings']),known=result['known_under_local_CSV_convention'],filename_conflicts=result['filename_conflicts'],research_seconds=state['continuous_research_seconds'])),flush=True)

if __name__=='__main__':main()
