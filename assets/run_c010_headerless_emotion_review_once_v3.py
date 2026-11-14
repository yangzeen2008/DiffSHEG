"""One bounded saved-JSON headerless review, no new CSV reads."""
import ast,base64,hashlib,importlib.util,json,secrets,subprocess,time
from pathlib import Path
import psutil
R=Path(__file__).resolve().parents[1];P=R/'logs/c010_original_emotion_annotation_CPU_20261109_v3'
LOC=R/'logs/c010_original_emotion_annotation_CPU_20261109_v1'
BASE='F:/study/DiffSHEG';RP=BASE+'/logs/'+P.name;RUN=BASE+'/logs/c010_original_emotion_annotation_real_LAN_20261109_once_v3';WORK=BASE+'/.lan-runtime/original_emotion_csv_v3'
ENTRY='assets/review_c010_headerless_emotion_rows_lan_v3.py'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def bind(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def save(n,o):
    with (P/n).open('x',encoding='utf-8') as f:json.dump(o,f,indent=2,allow_nan=False)
def module(name,relative):
    s=importlib.util.spec_from_file_location(name,R/relative);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
    prep=time.monotonic();assert not P.exists();P.mkdir()
    old=R/'logs/c010_original_emotion_annotation_CPU_20261109_v2'
    compile(ast.parse((R/ENTRY).read_text('utf-8')),ENTRY,'exec')
    for target,source in [('prior_plan.json','plan.json'),('prior_rows.json','all_21_annotation_support_rows.json')]:
        with (P/target).open('xb') as f:f.write((old/source).read_bytes())
    ps=(old/'supervise.ps1').read_text('utf-8-sig').replace(old.name,P.name).replace('c010_original_emotion_annotation_real_LAN_20261109_once_v2',RUN.rsplit('/',1)[1]).replace('original_emotion_csv_v2','original_emotion_csv_v3').replace('audit_c010_original_emotion_csv_lan_v2.py',Path(ENTRY).name).replace('$limit=20','$limit=10').replace('*c010_recording_memory*','*review_c010_headerless_emotion_rows_lan_v3.py*')
    (P/'supervise.ps1').write_bytes(ps.encode('utf-8-sig'))
    parse="$e=$null;$t=$null;[System.Management.Automation.Language.Parser]::ParseFile('"+str(P/'supervise.ps1')+"',[ref]$t,[ref]$e)|Out-Null;if($e.Count){throw ($e|Out-String)};Write-Output 'PARSE_OK'"
    checked=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-EncodedCommand',base64.b64encode(parse.encode('utf-16le')).decode()],capture_output=True,text=True,timeout=15)
    assert checked.returncode==0 and 'PARSE_OK' in checked.stdout,checked.stderr
    prior=read(old/'plan.json');prior_seconds=read(old/'launch_state.json')['continuous_research_seconds'];assert prior_seconds+30<60
    plan=dict(status='FROZEN_SIX_SAVED_HEADERLESS_ROWS_REINTERPRETATION',nonce=secrets.token_hex(24),input_bindings={n:bind(P/n) for n in ('prior_plan.json','prior_rows.json')},
        shared_storage_family_roots=sorted(set(prior['shared_storage_family_roots']+[BASE+'/logs/'+old.name,BASE+'/logs/c010_original_emotion_annotation_real_LAN_20261109_once_v2',BASE+'/.lan-runtime/original_emotion_csv_v2',RP])),
        causal_control='Only reinterpret legally saved first records;all v2 unsupported statuses preserved;missing15 unchanged',
        schema='class_text,start,end,duration,class_id;exact5;finite;duration=end-start;integer0..7;text/code agree;00_netural accepted;no unseen raw_rows',
        sample_contract='21 saved rows,exact6 available;0 new CSV or arrays/models/fits/physical/Q',
        limits=dict(research_continuous_seconds=30,worker_watchdog_seconds=10,rss=256<<20,tree_rss=512<<20,storage_family=32<<30,output_plus_partial=1<<20,single_output=256<<10,prep_transfer_seconds=60),
        unit_ledger=dict(original_unit_seconds=60,prior_consumed=prior_seconds,current_continuous_cap=30,old_closed_balances_reused=False),
        stop_resume='Any identity/SHA/schema/time/resource mismatch stops;roots and claims consumed;no automatic retry',entry=bind(R/ENTRY),supervisor=bind(P/'supervise.ps1'))
    save('plan.json',plan);save('start_AUTHORIZED.json',dict(standing_autonomy_authorized=True,plan_sha256=bind(P/'plan.json')['sha256'],fresh_research_seconds=30,within_same_original60_second_unit=True,old_unused_budget_reused=False))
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
            sf.mkdir(RP);sf.mkdir(WORK)
            transfers=[(R/ENTRY,BASE+'/'+ENTRY),(P/'supervise.ps1',WORK+'/supervise.ps1')]+[(P/n,RP+'/'+n) for n in ('plan.json','start_AUTHORIZED.json','prior_plan.json','prior_rows.json')]
            transfer_bindings=[]
            for q,remote in transfers:
                raw=q.read_bytes();assert len(raw)<1<<20
                with sf.open(remote,'wx') as f:f.write(raw)
                with sf.open(remote,'rb') as f:assert f.read((1<<20)+1)==raw
                transfer_bindings.append(dict(local=str(q),remote=remote,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
            assert time.monotonic()-prep<60
            state.update(status='RUNNING_BOUNDED_CSV_AUDIT',preparation_transfer_seconds=time.monotonic()-prep);progress();start=time.monotonic()
            def deadline():assert time.monotonic()-start<30,'Continuous30seconds including readback+exit'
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
                try:stop=get(RUN+'/STOP.json','remote_STOP.json');state['preserved_stop']=stop
                except FileNotFoundError:pass
                raise RuntimeError('Preserved actual CSV STOP;no retry')
            result=get(RUN+'/result.json','result.json');rows=get(RUN+'/all_21_reinterpreted_annotation_support_rows.json','all_21_reinterpreted_annotation_support_rows.json');manifest=get(RUN+'/output_manifest.json','output_manifest.json')
            assert native['native_exit']==0 and native['stop_reason'] is None and result['records_reinterpreted']==6 and result['new_CSV_reads']==0
            for b in manifest['files']:
                name=Path(b['path']).name
                if (P/name).exists():raw=(P/name).read_bytes()
                else:raw=get(b['path'].replace('\\','/'),name);raw=(P/name).read_bytes()
                assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']
            for b in transfer_bindings:
                with sf.open(b['remote'],'rb') as f:raw=f.read((1<<20)+1)
                assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']
            for n,b in plan['input_bindings'].items():assert bind(P/n)==b
            ids=[native[k] for k in ('role_identity','launcher_identity','supervisor_identity')];assert all(x is not None for x in ids)
            checks=';'.join('$rows+=@{pid='+str(x['pid'])+';ct='+repr(x['create_time'])+'}' for x in ids)
            ps="$ErrorActionPreference='Stop';$rows=@();"+checks+";$checks=@();foreach($r in $rows){$p=Get-Process -Id $r.pid -ErrorAction SilentlyContinue;$alive=$false;if($p){$ct=[double]($p.StartTime.ToUniversalTime().Ticks-621355968000000000)/10000000.0;$alive=[math]::Abs($ct-$r.ct)-lt .0001};if($alive){throw 'Still alive'};$checks+=@{pid=$r.pid;create_time=$r.ct;matching_identity_alive=$alive}};$self=[Diagnostics.Process]::GetCurrentProcess();@{checks=$checks;query_identity=@{pid=$PID;create_time=[double]($self.StartTime.ToUniversalTime().Ticks-621355968000000000)/10000000.0}}|ConvertTo-Json -Depth 5 -Compress"
            deadline();_,out,err=client.exec_command('powershell.exe -NoProfile -NonInteractive -EncodedCommand '+base64.b64encode(ps.encode('utf-16le')).decode(),timeout=8)
            raw=out.read();er=err.read();qcode=out.channel.recv_exit_status();assert qcode==0,er;exits=json.loads(raw.decode('utf-8-sig'));deadline()
            save('independent_byte_and_identity_proof.json',dict(status='COMPLETE_BYTE_READBACK_AND_IDENTIFIED_EXITS',transfer_bindings=transfer_bindings,native=native,exits=exits,query_native_exit=qcode,continuous_research_seconds=time.monotonic()-start,limit_seconds=30,new_CSV_array_or_model_reads=0))
            state.update(status='COMPLETE_AVAILABLE_CSV_AUDIT_READBACK',actual_saved_rows_reinterpreted=6,continuous_research_seconds=time.monotonic()-start);progress()
    except BaseException as e:
        state.update(status='STOP',error=repr(e),continuous_research_seconds=(time.monotonic()-start if start is not None else None));progress();raise
    finally:client.close()
    print(json.dumps(dict(status=state['status'],result=result,research_seconds=state['continuous_research_seconds'])),flush=True)

if __name__=='__main__':main()
