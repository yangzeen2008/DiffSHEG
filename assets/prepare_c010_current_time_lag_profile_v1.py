"""Freeze one complete short CPU contract and only affected stdlib controls."""
import ast,csv,hashlib,importlib.util,json,math,os,secrets,subprocess,sys,time
from pathlib import Path
import psutil
R=Path(__file__).resolve().parents[1]
P=R/'logs/c010_current_time_lag_profile_CPU_20261109_v1'
BASE=R/'logs/c010_current_four_corner_signed_support_CPU_20261109_v2'
SHARED=R/'logs/c010_shared_audio_receiver_CPU_20261109_v1'
ENTRY='assets/measure_c010_current_time_lag_profile_v1.py'
CONTROLLER='tools/lan-training-setup/Run-Current-Time-Lag-Profile-v1.py'
def bind(q):
 b=q.read_bytes();return dict(path=str(q),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def main():
 started=time.monotonic();P.mkdir(exist_ok=False)
 def save(n,v):
  with(P/n).open('x',encoding='utf-8')as f:json.dump(v,f,indent=2,allow_nan=False)
 base=json.loads((BASE/'plan.json').read_text('utf-8'));shared=json.loads((SHARED/'plan.json').read_text('utf-8'))
 rb=json.loads((SHARED/'readback_manifest.json').read_text('utf-8'))
 local_by_remote={x['remote']['path'].replace('\\','/').lower():x for x in rb}
 def remote_binding(remote):
  x=local_by_remote[str(remote).replace('\\','/').lower()];b=bind(Path(x['local']))
  assert b['bytes']==x['remote']['bytes']and b['sha256']==x['remote']['sha256'];return x['remote']
 def barrier(name):
  x=next(x for x in rb if x['local']==str(SHARED/'evidence'/name));return remote_binding(x['remote']['path'])
 gen_b=barrier('generation_complete.json');met_b=barrier('metric_only_result.json');q_b=barrier('quality_decision/index.json')
 gen=json.loads((SHARED/'evidence/generation_complete.json').read_text('utf-8'))
 assert len(gen['receipts'])==40
 receipts={(x['case_id'],x['track']):x for x in gen['receipts']}
 cases=[];inputs={}
 def add(b):
  if b['path']in inputs:assert inputs[b['path']]==b
  inputs[b['path']]=b
 for c in base['cases']:
  c=dict(c);g=receipts[c['case_id'],c['track']]
  assert g['status']=='GENERATION_COMPLETE'and g['frames']==60 and g['label_payload_reads']==0
  c.update(capture=g['file'],conditions_sha256=g['conditions_sha256'],noise_sha256=g['noise_sha256'])
  for k in ['metric','metadata']:assert remote_binding(c[k]['path'])==c[k]
  remote_binding(c['capture']['path'])if c['capture']['path'].replace('\\','/').lower()in local_by_remote else None
  for k in ['metric','bundle','metadata','capture']:add(c[k])
  cases.append(c)
 assert len(cases)==40
 for cid in {x['case_id']for x in cases}:
  same=[x for x in cases if x['case_id']==cid]
  assert len(same)==4 and len({x['conditions_sha256']for x in same})==len({x['noise_sha256']for x in same})==1
 prior=json.loads((BASE/'final_delivery_manifest.json').read_text('utf-8'));known={x['path']:x for x in prior['files']}
 part=BASE/'analysis/all_320_case_group_support_partitions.csv';assert bind(part)==known[str(part)]
 with part.open(encoding='utf-8-sig',newline='')as f:rows=list(csv.DictReader(f))
 assert len(rows)==320
 reference={}
 for row in rows:
  key=row['case_id']+'_'+row['track'];kind='gesture'if row['kind']=='gesture_pairwise_rms_radians'else'face'
  reference.setdefault(key,{})[kind+'/'+row['group']]={k:float(row[k])for k in ['prediction_full_squared','prediction_within_block_mean_squared','prediction_cross_or_between_squared','target_full_squared','target_within_block_mean_squared','target_cross_or_between_squared']}
 assert len(reference)==40 and all(len(v)==8 for v in reference.values());save('reference.json',reference)
 ref=bind(P/'reference.json');add(ref)
 for b in [gen_b,met_b,q_b]:add(b)
 assert len(inputs)==164 and sum(x['bytes']for x in inputs.values())<40<<20
 sources=dict(base['source_bindings'])
 for n in ['assets/measure_c010_current_four_corner_signed_support_v1.py',ENTRY]:sources[n]=bind(R/n)['sha256']
 for n,h in sources.items():assert bind(R/n)['sha256']==h
 for n in [ENTRY,CONTROLLER]:compile(ast.parse((R/n).read_text('utf-8')),n,'exec')
 spec=importlib.util.spec_from_file_location('new_lag_definition',R/ENTRY);worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
 class Vec:
  def __init__(self,x):self.x=x
  def mean(self):return math.fsum(self.x)/len(self.x)
 class Matrix:
  def __init__(self,x):self.x=x
  def __getitem__(self,index):
   a,b=index;return Matrix([row[b]for row in self.x[a]])
  def diagonal(self,offset=0):return Vec([self.x[i][i+offset]for i in range(len(self.x)-offset)])
 values=[(i//10)*.1 for i in range(60)];matrix=Matrix([[(a-b)**2 for b in values]for a in values])
 curve=worker.profile_matrix(matrix,0,60);assert len(curve)==59
 assert math.isclose(2*sum((60-l)*v for l,v in enumerate(curve,1))/3600,7/120,abs_tol=1e-12)
 assert len(worker.profile_matrix(matrix,0,30))==len(worker.profile_matrix(matrix,30,60))==29
 assert math.isclose(.5*2*sum((60-l)*v for l,v in enumerate(curve,1))/3600,sum((x-sum(values)/60)**2 for x in values)/60,abs_tol=1e-12)
 io=worker.DiagnosticIO(P/'fake_role',[],[],['known.json'],[])
 assert io.permit(P/'fake_role/cases/known.json',True)
 denied=0
 for path in [R/'utils/rollout_objectives.py',R/'logs/c010_shared_audio_receiver_real_LAN_20261109_once_v1/result.json',P/'fake_role/cases/unknown.json']:
  try:io.audit('open',(str(path),'wb',os.O_CREAT))
  except PermissionError:denied+=1
 assert denied==io.rejections==len(io.details)==3
 ctr_spec=importlib.util.spec_from_file_location('new_lag_controller_definition',R/CONTROLLER);ctr=importlib.util.module_from_spec(ctr_spec);ctr_spec.loader.exec_module(ctr)
 (P/'launch.ps1').write_bytes(ctr.SCRIPT.encode('utf-8-sig'))
 assert '140' in ctr.SCRIPT and '4194304' in ctr.SCRIPT and '34359738368' in ctr.SCRIPT
 parse_code="$parseTokens=$null;$parseErrors=$null;[Management.Automation.Language.Parser]::ParseFile('"+str(P/'launch.ps1').replace("'","''")+"',[ref]$parseTokens,[ref]$parseErrors)|Out-Null;if(@($parseErrors).Count){throw 'PS parse failed'};ConvertTo-Json -InputObject @{errors=0;pid=$PID;create_time=([Diagnostics.Process]::GetCurrentProcess().StartTime.ToUniversalTime().ToString('o'))} -Compress"
 proc=subprocess.Popen(['powershell.exe','-NoProfile','-NonInteractive','-Command',parse_code],stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
 ident=dict(pid=proc.pid,create_time=psutil.Process(proc.pid).create_time());out,err=proc.communicate(timeout=20)
 assert proc.returncode==0,err.decode(errors='replace');parse=json.loads(out.decode('utf-8-sig'));assert parse['errors']==0
 try:alive=abs(psutil.Process(ident['pid']).create_time()-ident['create_time'])<1e-6
 except psutil.NoSuchProcess:alive=False
 assert not alive
 save('affected_control_result.json',dict(status='PASS_NEW_LAG_INDEX_FACE_FACTOR_OUTPUT_DENIAL_AND_ACTUAL_PS_PARSE_ONLY',
  profile_controls='Full59/first29/later29 and exact weighted-distance identity,facefactor1/2',new_IO_denial_events=io.details,
  actual_PS_parser=dict(native_exit=proc.returncode,identity=ident,matching_identity_alive=alive,result=parse),
  model_arrays_physical_Q_remote=0,not_action_quality=True,old_suites_or_real_IO_fixture_repeated=False))
 families=list(base['shared_family_roots'])
 for n in [str(BASE),str(R/'logs/c010_current_four_corner_signed_support_real_LAN_20261109_once_v2'),str(R/'.lan-runtime/current_four_corner_signed_support_v2'),str(P)]:
  if n not in families:families.append(n)
 plan=dict(role='current_all40_time_lag_profile_cpu_only',status='FROZEN_ONE_COMPLETE_ZERO_NEURAL_DIAGNOSTIC',nonce=secrets.token_hex(24),
  proposal_binding=bind(R/'logs/c010_causal_synthesis_v21_JSON_20261109_v1/selected_current_time_lag_diagnostic.json'),
  cases=cases,input_bindings=list(inputs.values()),reference=ref,generation_complete=gen_b,metric_complete=met_b,quality_index=q_b,
  source_bindings=sources,shared_family_roots=families,entry=ENTRY,entry_sha256=bind(R/ENTRY)['sha256'],
  hypothesis='H_LT: D10-D00 left/full60 deltaQshort1..9>=0 AND deltaQlong30..59<0;equal two seeds per source thenfive sources;UNMEASURED',
  complete_output='40cases*8groups*(59+29+29)=37440rows;all6comparisons,case/source/panel;320full group comparisons and existing block geometry',
  budget=dict(total_seconds=180,role_setup_seconds=10,role_physical_seconds=120,role_final_seconds=10,role_parent_deadline=140,
   CPU_tree_RSS_bytes=2<<30,CPU_available_RAM_min_bytes=4<<30,disk_free_min_bytes=16<<30,new_output_scalar_bytes=4<<20,single_JSON_max_bytes=1<<20,
   input_bytes=40<<20,software_bytes=16<<30,all_old_current_new_families_combined_bytes=32<<30,work_bytes=1<<20,
   preparation_transfer_seconds=180,preparation_transfer_separate=True,watchdog_interval_seconds=.2,no_OS_instant_isolation_claim=True,
   GPU_initialization_allowed=False,old_unused_budget_reused=False),
  fixed_host='192.168.50.158/WIN-V3J7UIJ7742/Administrator',host_key='SHA256:U3foVZA/I/RNhdkDI5Ki65naleftykBetPMzZb6YjgQ',
  no_training_generation_model_risk_VJP_optimizer_checkpoint_fullproducer_Q=True,original_quality_and_UNKNOWNs='PRESERVED',
  source_and_metadata_preparation_only=True,automatic_retry=False,independent_output_root=ctr.RUN,
  current_D00_E9_array_allowed_only_exact_registered_case=True,old_candidate_arrays_or_sealed_outputs_forbidden=True)
 save('plan.json',plan)
 save('start_AUTHORIZED.json',dict(status='STANDING_AUTONOMY_ONE_SHORT_CPU_DIAGNOSTIC',standing_autonomy_authorized=True,
  authority='Latest recurring research instruction: autonomous bounded causal analysis,freeze full contract before experiments;no human start token required',
  scope='Current40 already-generated/fully-scored packages,zero neural calls,one exclusive attempt',
  fresh_research_cap_seconds=180,old_unused_budget_reused=False,plan_sha256=bind(P/'plan.json')['sha256'],
  checkpoint_training_generation_authorized=False,no_default_inference_change=True))
 save('preparation.json',dict(status='FROZEN_COMPLETE_CURRENT_LAG_DIAGNOSTIC_READY_ONCE',sources=len(sources),inputs=len(inputs),
  input_bytes=sum(x['bytes']for x in inputs.values()),cases=40,profile_rows=37440,affected_controls_native_exit=0,
  analysis_or_model_on_real_arrays=False,remote_started=False,preparation_seconds=time.monotonic()-started,
  sources_binding=bind(R/ENTRY),controller_binding=bind(R/CONTROLLER),source_reference=bind(part)))
 print(json.dumps(dict(status='READY_CURRENT_ALL40_TIME_LAG_CPU_ONCE',sources=len(sources),inputs=len(inputs),native_PS_parse=0)))
if __name__=='__main__':main()
