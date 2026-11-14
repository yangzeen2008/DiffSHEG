"""Dedicated E186 CPU-only native containment rehearsal, never a model worker.

Default describe does not read a file, query a process or native clock, or launch
a child. Explicit CPU entry needs source-bound inherited fixture ownership.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
SOURCE='assets/development_sampling_full_cpu_worker_v1.py'
NAMESPACE='logs/e186_full_native_supervisor_20261011/cpu_native_rehearsal_v1'
class WorkerError(ValueError):pass
def require(ok,message):
 if not ok:raise WorkerError(message)
def strict_json(raw):
 require(type(raw) is str and 0<len(raw.encode('utf8'))<=16384,'Bounded CPU worker metadata')
 def pairs(rows):
  result={}
  for key,value in rows:
   require(key not in result,'Duplicate CPU metadata key');result[key]=value
  return result
 try:return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda value:(_ for _ in ()).throw(WorkerError('Nonfinite metadata')))
 except (TypeError,ValueError) as error:raise WorkerError('Strict CPU worker JSON required') from error
def fixture_scope(environment):
 require(type(environment) is dict and all(type(k) is str and type(v) is str for k,v in environment.items()),'String CPU environment')
 require(environment.get('DIFFSHEG_FULL_FIXTURE_ONLY')=='1' and environment.get('CUDA_VISIBLE_DEVICES')=='','Explicit CPU fixture with GPU hidden')
 source=strict_json(environment.get('DIFFSHEG_FULL_WORKER_SOURCE_JSON',''))
 require(type(source) is dict and set(source)=={'path','bytes','sha256'} and source['path']==SOURCE
  and type(source['bytes']) is int and 0<source['bytes']<=65536 and type(source['sha256']) is str
  and re.fullmatch('[0-9a-f]{64}',source['sha256']) is not None,'Exact fixed CPU worker source binding')
 output=Path(environment.get('DIFFSHEG_OWNER_OUTPUT_DIR','')).absolute()
 require(output==ROOT/NAMESPACE,'Dedicated immutable CPU rehearsal namespace')
 return source,output
def verify_source(source):
 path=ROOT/SOURCE
 for member in (path,*path.parents):
  require(not member.is_symlink() and not getattr(member.lstat(),'st_file_attributes',0)&0x400,'Plain source ancestors')
 before=path.stat();raw=path.read_bytes();after=path.stat()
 require((before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns)
  and len(raw)==source['bytes'] and hashlib.sha256(raw).hexdigest()==source['sha256'],'Original bound CPU worker source changed')
def child_command():return [sys.executable,'-B',str(ROOT/SOURCE),'--cpu-child']
def publish_json(output,name,value):
 require(name in ('worker_resources.json','cpu_child_identity.json','cpu_worker_identity.json'),'Fixed CPU artifact name')
 require(output==ROOT/NAMESPACE and output.is_dir(),'Existing dedicated CPU output directory')
 for member in (output,*output.parents):require(not member.is_symlink() and not getattr(member.lstat(),'st_file_attributes',0)&0x400,'Plain CPU artifact ancestors')
 raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
 require(0<len(raw)<=16384,'Bounded CPU-only artifact')
 with (output/name).open('xb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
def block_framework_imports():
 import builtins
 original=builtins.__import__
 def checked(name,*args,**kwargs):
  require(name.split('.')[0] not in ('torch','numpy','models','datasets','pynvml','nvidia','paramiko','requests'),'CPU rehearsal forbids framework/data/network import')
  return original(name,*args,**kwargs)
 builtins.__import__=checked
 return original
def owner_chain(process,owner):
 rows=[];seen={process.pid};current=process.parent()
 while current is not None and len(rows)<8:
  require(current.pid not in seen,'Acyclic original CPU owner ancestry');seen.add(current.pid)
  row=dict(pid=current.pid,create_time=current.create_time(),ppid=current.ppid(),exe=current.exe())
  rows.append(row)
  if dict(pid=row['pid'],create_time=row['create_time'])==owner:return rows
  current=current.parent()
 raise WorkerError('Original CPU owner birth not in bounded ancestry')
def run_cpu(mode,environment=None):
 environment=dict(os.environ) if environment is None else environment
 require(mode in ('worker','child'),'Exact CPU-only rehearsal role')
 source,output=fixture_scope(environment)
 verify_source(source)
 require(output.is_dir(),'Original parent-created CPU output')
 block_framework_imports()
 if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
 import psutil
 from assets import development_sampling_full_supervisor_v1 as full
 from assets import development_sampling_qpc_contract_v1 as qpc
 manifest=strict_json(environment.get('DIFFSHEG_FULL_MANIFEST_JSON',''))
 snapshots=full.capture_sources(manifest,source)
 clock=qpc.clock_module();native=clock.NativeQPC()
 process=psutil.Process(os.getpid())
 own=dict(pid=process.pid,create_time=process.create_time())
 descriptor=strict_json(environment['DIFFSHEG_OWNER_QPC_DESCRIPTOR_JSON'])
 owner=dict(pid=int(environment['DIFFSHEG_OWNER_PID']),create_time=float(environment['DIFFSHEG_OWNER_CREATE_TIME']))
 actual_owner=psutil.Process(owner['pid'])
 require(dict(pid=actual_owner.pid,create_time=actual_owner.create_time())==owner,'Original live CPU owner birth')
 ancestors=owner_chain(process,owner)
 require(environment.get('DIFFSHEG_FULL_ACTUAL_EXE')==actual_owner.exe()==process.exe(),'Original actual Python executable')
 launch=environment.get('DIFFSHEG_FULL_LAUNCH_EXE')
 require(type(launch) is str and Path(launch).is_absolute() and process.cmdline()[1:]==['-B',str(ROOT/SOURCE),'--cpu-'+mode],'Exact fixed CPU role arguments')
 if mode=='child':
  expected=strict_json(environment.get('DIFFSHEG_FULL_CPU_PARENT_JSON',''))
  require(type(expected) is dict and set(expected)=={'pid','create_time'},'Original CPU parent identity shape')
  parents=[row for row in ancestors[:-1] if dict(pid=row['pid'],create_time=row['create_time'])==expected]
  require(len(parents)==1 and ancestors.index(parents[0]) in (0,1),'Original CPU parent through at most one launcher')
  parent=psutil.Process(expected['pid'])
  require(parent.create_time()==expected['create_time'] and parent.exe()==process.exe()
   and parent.cmdline()[1:]==['-B',str(ROOT/SOURCE),'--cpu-worker'],'Original fixed source CPU parent command')
  if ancestors.index(parents[0])==1:
   require(ancestors[0]['exe']==launch and ancestors[0]['ppid']==parent.pid,'Original CPU child launcher chain')
  qpc.require_domain(descriptor,native.sample())
  publish_json(output,'cpu_child_identity.json',dict(schema='e186_cpu_child_fixture_identity_v1',fixture_only=True,cpu_only=True,
   owner=owner,parent=expected,worker=own,source=source,exe=process.exe(),ppid=process.ppid(),ancestors=ancestors,model_calls=0))
 else:
  sample=native.sample()
  observed=dict(**own,ppid=process.ppid(),exe=process.exe(),ancestor_chain=ancestors)
  full.validate_cpu_worker_context(environment,output=output,owner_observation=owner,worker_observation=observed,sample=sample)
  original_path=Path(environment.get('DIFFSHEG_FULL_ORIGINAL_IDENTITY_PATH','')).absolute()
  require(original_path==output/'original_popen_identity.json' and not original_path.is_symlink(),'Fixed original suspended identity artifact')
  require(0<original_path.stat().st_size<=16384,'Bounded original identity envelope')
  original=strict_json(original_path.read_text(encoding='utf8'))
  require(type(original) is dict and set(original)=={'schema','fixture_only','nonce','owner','clock_descriptor','original_popen_identity'}
   and original['schema']=='development_sampling_full_original_popen_identity_v1' and original['fixture_only'] is True
   and original['nonce']==environment['DIFFSHEG_OWNER_NONCE'] and original['owner']==owner
   and original['clock_descriptor']==descriptor,'Original suspended identity envelope joins owner and clock')
  original_id={name:original['original_popen_identity'][name] for name in ('pid','create_time')}
  require(original_id==own or any(dict(pid=row['pid'],create_time=row['create_time'])==original_id for row in ancestors[:-1]),'Original Popen birth in CPU worker chain')
  publish_json(output,'cpu_worker_identity.json',dict(schema='e186_cpu_direct_fixture_identity_v1',fixture_only=True,cpu_only=True,
   owner=owner,worker=own,source=source,exe=process.exe(),ppid=process.ppid(),ancestors=ancestors,model_calls=0))
  print(json.dumps(dict(schema='development_sampling_owned_worker_identity_v1',nonce=environment['DIFFSHEG_OWNER_NONCE'],owner_pid=owner['pid'],pid=own['pid']),sort_keys=True),flush=True)
  import subprocess
  child_env=dict(environment);child_env['DIFFSHEG_FULL_CPU_PARENT_JSON']=json.dumps(own,sort_keys=True,separators=(',',':'))
  # One exact CPU child only, inheriting the Job. No shell or breakaway flag.
  subprocess.Popen(child_command(),shell=False,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=sys.stderr,
   env=child_env,cwd=str(ROOT),creationflags=0x08000000)
  rss=process.memory_info().rss
  for child in process.children(recursive=True):rss+=child.memory_info().rss
  publish_json(output,'worker_resources.json',dict(schema='development_sampling_full_resources_v1',nonce=environment['DIFFSHEG_OWNER_NONCE'],
   owner=owner,worker=own,clock_descriptor=descriptor,sample=native.sample(),field_calls=0,cuda_allocated_bytes=0,
   worker_tree_rss_bytes=rss,fixture_only=True,cpu_only=True))
 # Original parent STOP/hard cleanup ends both waiting CPU processes.
 # A fixed local escape bound is an error, not renewal of the 900s descriptor.
 full.recheck_sources(snapshots)
 started=time.monotonic()
 while time.monotonic()-started<15:
  sample=native.sample();qpc.require_domain(descriptor,sample)
  require(sample['tick']<descriptor['owner_deadline_tick'],'Original CPU owner deadline exhausted')
  time.sleep(.01)
 raise WorkerError('CPU waiting worker escaped the planned bounded native STOP')
def describe():
 return dict(schema='e186_full_cpu_worker_v1',status='DESCRIBE_ONLY_CPU_REHEARSAL_NO_IO',fixture_only=True,cpu_only=True,
  native_calls=0,process_launches=0,model_calls=0,optimizer_updates=0,scientific_completion=False,actual_authority=False)
def main(argv=None):
 argv=list(sys.argv[1:] if argv is None else argv)
 if not argv or argv==['--describe']:print(json.dumps(describe(),sort_keys=True));return 0
 if argv not in (['--cpu-worker'],['--cpu-child']):return 2
 try:run_cpu('worker' if argv==['--cpu-worker'] else 'child')
 except BaseException as error:
  sys.stderr.write(type(error).__name__+': '+str(error)+'\n');return 2
 return 0
if __name__=='__main__':raise SystemExit(main())
