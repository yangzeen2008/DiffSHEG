# -*- coding: utf-8 -*-
"""Loopback-only exact asset allowlist; DEBUG-only exports, bounded owned server."""
from pathlib import Path
import hashlib,json,os,re,subprocess,sys,time,uuid
ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_local_rehearsal_20261021';OUT=ROOT/NS;PACKAGE=OUT/'package'
def read(p):return json.loads(p.read_text('utf8'))
def save(path,obj):
    with path.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
def check(b):
    p=ROOT/b['path'];assert p.stat().st_size==b['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==b['sha256']
def serve(run):
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    from urllib.parse import urlsplit,unquote
    manifest=read(OUT/'package_manifest_v1.json');config=read(PACKAGE/'public_config.json')
    for b in manifest['package_files']:check(b)
    paths={'/'+(ROOT/b['path']).relative_to(PACKAGE).as_posix():ROOT/b['path'] for b in manifest['package_files']};paths['/']=PACKAGE/'index.html'
    mime={'.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.js':'text/javascript; charset=utf-8','.json':'application/json; charset=utf-8','.mp4':'video/mp4','.png':'image/png'}
    started=time.monotonic();exports=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,format,*args):
            with (run/'requests.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(method=self.command,path=urlsplit(self.path).path,message=format%args),ensure_ascii=False)+'\n')
        def do_HEAD(self):self.get(True)
        def do_GET(self):self.get(False)
        def get(self,head):
            path=paths.get(unquote(urlsplit(self.path).path))
            if path is None:self.headers_out(404,0,'text/plain');return
            size=path.stat().st_size;start=0;end=size-1;code=200
            value=self.headers.get('Range')
            if value:
                match=re.fullmatch(r'bytes=(\d+)-(\d*)',value)
                if not match:self.headers_out_416(size);return
                start=int(match[1]);end=min(size-1,int(match[2])) if match[2] else size-1
                if start>end or start>=size:self.headers_out_416(size);return
                code=206
            self.headers_out(code,end-start+1,mime.get(path.suffix,'application/octet-stream'),size,start,end)
            if not head:
                try:
                    with path.open('rb') as f:
                        f.seek(start);remaining=end-start+1
                        while remaining:
                            data=f.read(min(65536,remaining))
                            if not data:break
                            self.wfile.write(data);remaining-=len(data)
                except (BrokenPipeError,ConnectionResetError):pass
        def headers_out(self,code,length,kind,size=None,start=0,end=0):
            # BaseHTTPRequestHandler already uses self.headers for the request headers.
            self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(length));self.send_header('Cache-Control','no-store');self.send_header('Accept-Ranges','bytes')
            self.send_header('X-Content-Type-Options','nosniff');self.send_header('Referrer-Policy','no-referrer');self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; media-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
            if code==206:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
            self.end_headers()
        def headers_out_416(self,size):self.send_response(416);self.send_header('Content-Range',f'bytes */{size}');self.send_header('Content-Length','0');self.end_headers()
        def do_POST(self):
            origin=f'http://127.0.0.1:{self.server.server_port}'
            try:
                assert urlsplit(self.path).path=='/api/debug-export' and self.headers.get('Origin')==origin
                length=int(self.headers.get('Content-Length','0'));assert 0<length<=16384
                data=json.loads(self.rfile.read(length));assert set(data)=={'data_kind','human_responses','records'} and data['data_kind']=='DEBUG' and data['human_responses']==0 and len(data['records'])==1
                r=data['records'][0];assert set(r)=={'mode','session_slot','trial_id','protocol_sha256','media_sha256','choice','cannot_judge_reason','complete_playbacks','playback_error','elapsed_ms','complete_watch_ms'}
                assert r['mode']=='DEBUG' and r['session_slot']=='DEBUG_LOCAL' and r['trial_id']==config['trial_id'] and r['protocol_sha256']==config['protocol_sha256'] and r['media_sha256']==config['media_sha256']
                assert r['choice'] in ('A','B','tie','cannot_judge') and 1<=r['complete_playbacks']<=3 and r['playback_error'] is False and r['elapsed_ms']>=3500 and r['complete_watch_ms']>=3840
                if r['choice']=='cannot_judge':assert r['cannot_judge_reason'] in ('audio_or_display','movement_unreadable','instructions_unclear','other')
                else:assert r['cannot_judge_reason'] is None
                name='DEBUG_'+uuid.uuid4().hex+'.json';export=dict(data_kind='DEBUG',not_human_data=True,human_responses=0,records=[r]);save(run/name,export);exports.append(name)
                receipt=dict(data_kind='DEBUG',not_human_data=True,human_responses=0,debug_records=1,debug_file=name,record=r);raw=json.dumps(receipt,ensure_ascii=False).encode('utf8');self.headers_out(200,len(raw),'application/json; charset=utf-8');self.wfile.write(raw)
            except (AssertionError,ValueError,TypeError,KeyError):self.headers_out(400,0,'text/plain')
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);server.daemon_threads=True;server.timeout=.25
    save(run/'ready.json',dict(url=f'http://127.0.0.1:{server.server_port}/',pid=os.getpid(),bind_address='127.0.0.1',allowed_asset_paths=sorted(paths),mode='DEBUG',human_responses=0))
    try:
        while time.monotonic()-started<900 and not (run/'STOP.json').exists():server.handle_request()
    finally:
        server.server_close();save(run/'server_closed.json',dict(elapsed_seconds=time.monotonic()-started,debug_exports=exports,human_responses=0,server_closed=True))
def main():
    import psutil
    assert psutil.virtual_memory().available>512<<20
    manifest=read(OUT/'package_manifest_v1.json')
    for b in manifest['package_files']:check(b)
    run=OUT/'runs'/('r_'+uuid.uuid4().hex[:12]);run.mkdir(parents=True);start=time.monotonic();peak=0;reason=None
    save(run/'launch.json',dict(controller_pid=os.getpid(),server_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),CPU_seconds=900,RSS_limit_bytes=256<<20))
    with (run/'stdout.txt').open('xb') as log:
        child=subprocess.Popen([sys._base_executable,'-I','-S','-B','-X','utf8',str(Path(__file__).resolve()),'--serve',str(run)],cwd=str(ROOT),env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),stdout=log,stderr=subprocess.STDOUT)
        process=psutil.Process(child.pid);birth=process.create_time();save(run/'owned_process_start.json',dict(pid=child.pid,birth=birth))
        printed=False
        try:
            while child.poll() is None:
                try:peak=max(peak,process.memory_info().rss)
                except psutil.NoSuchProcess:pass
                if not printed and (run/'ready.json').exists():print(json.dumps(dict(run=run.relative_to(ROOT).as_posix(),**read(run/'ready.json'))),flush=True);printed=True
                if time.monotonic()-start>905:reason='905-second controller cap'
                if peak>256<<20:reason='256MiB RSS cap'
                if (run/'STOP.json').exists() and time.monotonic()-start>905:reason='STOP grace expired'
                if reason:child.kill();break
                time.sleep(.2)
            code=child.wait(timeout=15)
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    for b in manifest['package_files']:check(b)
    save(run/'process_exit.json',dict(returncode=code,stop_reason=reason,pid=child.pid,birth=birth,elapsed_seconds=time.monotonic()-start,peak_RSS_bytes=peak,process_exited_and_reaped=True,package_unchanged=True,human_responses=0))
    print(json.dumps(dict(run=run.relative_to(ROOT).as_posix(),returncode=code,peak_RSS_bytes=peak,human_responses=0)),flush=True)
    assert code==0 and reason is None
if __name__=='__main__':
    if '--serve' in sys.argv:serve(Path(sys.argv[-1]).resolve())
    else:main()
