"""Fixed isolated direct-base CPU worker for one E187 native STOP rehearsal."""
from pathlib import Path
import hashlib
import json
import os
import re
import sys
import time
ROOT=Path(__file__).absolute().parents[1]
SOURCE='assets/development_sampling_full_cpu_worker_v2.py'
NAMESPACE='logs/e187_direct_runtime_cpu_stop_20261011/cpu_native_rehearsal_v1'
class WorkerError(ValueError):pass
def require(ok,message):
 if not ok:raise WorkerError(message)
def strict_json(raw):
 require(type(raw) is str and 0<len(raw.encode('utf8'))<=16384,'Bounded CPU worker metadata')
 def pairs(rows):
  result={}
  for k,v in rows:require(k not in result,'Duplicate CPU metadata key');result[k]=v
  return result
 try:return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(WorkerError('Nonfinite metadata')))
 except (TypeError,ValueError) as error:raise WorkerError('Strict CPU worker JSON') from error
def fixture_scope(environment):
 require(type(environment) is dict and all(type(k) is str and type(v) is str for k,v in environment.items()),'String CPU environment')
 require(environment.get('DIFFSHEG_FULL_FIXTURE_ONLY')=='1' and environment.get('CUDA_VISIBLE_DEVICES')=='','Explicit CPU fixture; GPU hidden')
 require(not any(k=='__PYVENV_LAUNCHER__' or k=='VIRTUAL_ENV' or k.startswith('PYTHON') for k in environment),'Sanitized isolated runtime')
 source=strict_json(environment.get('DIFFSHEG_FULL_WORKER_SOURCE_JSON',''))
 require(type(source) is dict and set(source)=={'path','bytes','sha256'} and source['path']==SOURCE and type(source['bytes']) is int
  and 0<source['bytes']<=65536 and type(source['sha256']) is str and re.fullmatch('[0-9a-f]{64}',source['sha256']) is not None,'Exact frozen CPU source')
 output=Path(environment.get('DIFFSHEG_OWNER_OUTPUT_DIR','')).absolute();require(output==ROOT/NAMESPACE,'Fresh fixed E187 namespace')
 return source,output
def verify_source(source):
 path=ROOT/SOURCE
 for member in (path,*path.parents):require(not member.is_symlink() and not getattr(member.lstat(),'st_file_attributes',0)&0x400,'Plain source ancestry')
 before=path.stat();raw=path.read_bytes();after=path.stat()
 require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
  and len(raw)==source['bytes'] and hashlib.sha256(raw).hexdigest()==source['sha256'],'Original CPU source custody')
def child_command(base):return [base,'-I','-S','-B',str(ROOT/SOURCE),'--cpu-child']
def publish_json(output,name,value):
 require(name in ('worker_resources.json','cpu_child_identity.json','cpu_worker_identity.json'),'Fixed artifact filename')
 require(output==ROOT/NAMESPACE and output.is_dir(),'Original dedicated CPU output')
 for member in (output,*output.parents):require(not member.is_symlink() and not getattr(member.lstat(),'st_file_attributes',0)&0x400,'Plain output ancestry')
 raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8');require(0<len(raw)<=16384,'Bounded CPU handshake')
 with (output/name).open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
def block_framework_imports():
 import builtins
 original=builtins.__import__
 def checked(name,*args,**kwargs):
  require(name.split('.')[0] not in ('torch','numpy','models','datasets','pynvml','nvidia','paramiko','requests'),'CPU fixture forbids framework/data/network')
  return original(name,*args,**kwargs)
 builtins.__import__=checked;return original
def owner_chain(process,owner):
 rows=[];seen={process.pid};current=process.parent()
 while current is not None and len(rows)<3:
  require(current.pid not in seen,'Acyclic owner chain');seen.add(current.pid)
  row=dict(pid=current.pid,create_time=current.create_time(),ppid=current.ppid(),exe=current.exe());rows.append(row)
  if dict(pid=row['pid'],create_time=row['create_time'])==owner:return rows
  current=current.parent()
 raise WorkerError('Original owner birth missing')
def run_cpu(mode,environment=None):
 environment=dict(os.environ) if environment is None else environment
 require(mode in ('worker','child'),'Exact CPU role');source,output=fixture_scope(environment);verify_source(source)
 require(output.is_dir(),'Original parent output exists');block_framework_imports()
 # -I/-S/-B are required before introducing any repository or extension code.
 require(sys.flags.isolated==1 and sys.flags.no_site==1 and sys.flags.ignore_environment==1 and sys.dont_write_bytecode is True,'Fixed isolated/no-site/no-cache-write flags')
 sys.path.insert(0,str(ROOT))
 from assets import development_sampling_cpu_runtime_v1 as runtime
 profile=runtime.validate_profile(strict_json(environment.get('DIFFSHEG_FULL_RUNTIME_PROFILE_JSON','')))
 runtime.validate_isolated_worker(profile)
 runtime_snapshot=runtime.capture_runtime(profile);psutil,runtime_receipt=runtime.load_psutil(profile,runtime_snapshot)
 from assets import development_sampling_full_supervisor_v2 as full
 from assets import development_sampling_qpc_contract_v1 as qpc
 manifest=strict_json(environment.get('DIFFSHEG_FULL_MANIFEST_JSON',''));snapshots=full.capture_sources(manifest,source)
 clock=qpc.clock_module();native=clock.NativeQPC();process=psutil.Process(os.getpid());own=dict(pid=process.pid,create_time=process.create_time())
 descriptor=strict_json(environment['DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON']);owner=dict(pid=int(environment['DIFFSHEG_OWNER_PID']),create_time=float(environment['DIFFSHEG_OWNER_CREATE_TIME']))
 actual_owner=psutil.Process(owner['pid']);require(dict(pid=actual_owner.pid,create_time=actual_owner.create_time())==owner,'Original live owner birth')
 ancestors=owner_chain(process,owner);base=profile['base_executable']
 require(environment.get('DIFFSHEG_FULL_ACTUAL_EXE')==environment.get('DIFFSHEG_FULL_LAUNCH_EXE')==base==actual_owner.exe()==process.exe(),'Exact direct base executable')
 require(process.cmdline()==[base,'-I','-S','-B',str(ROOT/SOURCE),'--cpu-'+mode],'Exact fixed isolated role argv')
 sample=native.sample();qpc.require_domain(descriptor,sample)
 if mode=='child':
  expected=strict_json(environment.get('DIFFSHEG_FULL_CPU_PARENT_JSON',''));require(type(expected) is dict and set(expected)=={'pid','create_time'},'Original CPU parent pair')
  require(len(ancestors)==2 and process.ppid()==expected['pid'] and dict(pid=ancestors[0]['pid'],create_time=ancestors[0]['create_time'])==expected,'Child directly owned by original CPU worker')
  parent=psutil.Process(expected['pid']);require(parent.create_time()==expected['create_time'] and parent.exe()==base
   and parent.cmdline()==[base,'-I','-S','-B',str(ROOT/SOURCE),'--cpu-worker'],'Exact original parent source/argv')
  publish_json(output,'cpu_child_identity.json',dict(schema='e187_cpu_child_fixture_identity_v2',fixture_only=True,cpu_only=True,nonce=environment['DIFFSHEG_OWNER_NONCE'],
   clock_descriptor=descriptor,owner=owner,parent=expected,worker=own,source=source,exe=base,ppid=process.ppid(),ancestors=ancestors,model_calls=0,runtime_load_receipt=runtime_receipt,sample=sample))
 else:
  require(len(ancestors)==1,'No redirector in original CPU worker chain')
  full.validate_cpu_worker_context(environment,output=output,owner_observation=owner,
   worker_observation=dict(**own,ppid=process.ppid(),exe=base,ancestor_chain=ancestors),sample=sample)
  original_path=Path(environment.get('DIFFSHEG_FULL_ORIGINAL_IDENTITY_PATH','')).absolute()
  require(original_path==output/'original_popen_identity.json' and not original_path.is_symlink() and 0<original_path.stat().st_size<=16384,'Fixed bounded original Popen envelope')
  original=strict_json(original_path.read_text(encoding='utf8'))
  require(type(original) is dict and set(original)=={'schema','fixture_only','nonce','owner','clock_descriptor','original_popen_identity'}
   and original['schema']=='development_sampling_full_original_popen_identity_v2' and original['fixture_only'] is True and original['nonce']==environment['DIFFSHEG_OWNER_NONCE']
   and original['owner']==owner and original['clock_descriptor']==descriptor and {k:original['original_popen_identity'][k] for k in own}==own,'Original direct Popen birth and owner descriptor')
  publish_json(output,'cpu_worker_identity.json',dict(schema='e187_cpu_direct_fixture_identity_v2',fixture_only=True,cpu_only=True,nonce=environment['DIFFSHEG_OWNER_NONCE'],
   clock_descriptor=descriptor,owner=owner,worker=own,source=source,exe=base,ppid=process.ppid(),ancestors=ancestors,model_calls=0,runtime_load_receipt=runtime_receipt,sample=sample))
  print(json.dumps(dict(schema='development_sampling_owned_worker_identity_v1',nonce=environment['DIFFSHEG_OWNER_NONCE'],owner_pid=owner['pid'],pid=own['pid']),sort_keys=True),flush=True)
  import subprocess
  child_env=dict(environment);child_env['DIFFSHEG_FULL_CPU_PARENT_JSON']=json.dumps(own,sort_keys=True,separators=(',',':'))
  subprocess.Popen(child_command(base),shell=False,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=sys.stderr,env=child_env,cwd=str(ROOT),creationflags=profile['child_creation_flags'])
  rss=process.memory_info().rss
  for child in process.children(recursive=True):rss+=child.memory_info().rss
  publish_json(output,'worker_resources.json',dict(schema='development_sampling_full_resources_v2',nonce=environment['DIFFSHEG_OWNER_NONCE'],owner=owner,worker=own,
   clock_descriptor=descriptor,sample=native.sample(),field_calls=0,cuda_allocated_bytes=0,worker_tree_rss_bytes=rss,fixture_only=True,cpu_only=True))
 full.recheck_sources(snapshots);require(runtime.recheck_runtime(runtime_snapshot),'Original CPU runtime changed before wait')
 started=time.monotonic()
 while time.monotonic()-started<15:
  sample=native.sample();qpc.require_domain(descriptor,sample);require(sample['tick']<descriptor['owner_deadline_tick'],'Original owner deadline exhausted');time.sleep(.01)
 raise WorkerError('Fixed CPU waiting fixture escaped original planned STOP')
def describe():return dict(schema='e187_full_cpu_worker_v2',status='DESCRIBE_ONLY_NO_IO',fixture_only=True,cpu_only=True,native_calls=0,process_launches=0,model_calls=0,actual_authority=False,scientific_completion=False)
def main(argv=None):
 argv=list(sys.argv[1:] if argv is None else argv)
 if not argv or argv==['--describe']:print(json.dumps(describe(),sort_keys=True));return 0
 if argv not in (['--cpu-worker'],['--cpu-child']):return 2
 try:run_cpu('worker' if argv==['--cpu-worker'] else 'child')
 except BaseException as error:sys.stderr.write(type(error).__name__+': '+str(error)+'\n');return 2
 return 0
if __name__=='__main__':raise SystemExit(main())
