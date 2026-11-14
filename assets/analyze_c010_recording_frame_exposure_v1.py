"""Complete integer exposure map from existing metadata; no motion arrays."""
import ast,csv,gzip,hashlib,io,json,time
from fractions import Fraction
from pathlib import Path
R=Path(__file__).resolve().parents[1]
P=R/'logs/c010_recording_frame_exposure_JSON_20261109_v1'
PREV=R/'logs/c010_window_selection_provenance_JSON_20261109_v1'
def bind(q):
 b=q.read_bytes();return dict(path=str(q),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def main():
 start=time.monotonic();P.mkdir(exist_ok=False)
 def save(n,v):
  with(P/n).open('x',encoding='utf-8')as f:json.dump(v,f,indent=2,allow_nan=False)
 save('scope.json',dict(question='What frame-level exposure follows from the authenticated window grid and configured prefix mixture,and is it independently causal?',
  permitted='Existing468clip metadata,original source AST,integer/fraction algebra and compressed CSV',
  forbidden='Motion/GT/HuBERT/weights arrays,production imports/execution,model/gradient/physical/Q/remote/new budget',
  expectation='Equal weight per window as a declared dataset reference measure;not actual random modes or Adam influence'))
 m=json.loads((PREV/'delivery_manifest.json').read_text('utf-8'));known={x['path']:x for x in m['files']}
 q=PREV/'all_468_clip_grid_counts.csv';assert bind(q)==known[str(q)]
 with q.open(encoding='utf-8-sig',newline='')as f:clips=list(csv.DictReader(f))
 assert len(clips)==468
 plan=json.loads((R/'logs/c010_shared_audio_receiver_CPU_20261109_v1/plan.json').read_text('utf-8'))
 sources=['assets/c010_antithetic_learning_backend_v1.py','assets/c010_antithetic_pair_cold_v1.py','utils/c010_antithetic_learning_cpu_v1.py']
 inputs=[bind(q)];ex=[]
 for name in sources:
  p=R/name;b=bind(p);assert b['sha256']==plan['source_bindings'][name];inputs.append(b)
  s=p.read_text('utf-8');t=ast.parse(s)
  for n in ast.walk(t):
   if isinstance(n,(ast.FunctionDef,ast.ClassDef))and n.name in ['BatchPlan','_gradient_branch','paired_microbatch']:
    ex.append(dict(path=name,name=n.name,start=n.lineno,stop=n.end_lineno,source=ast.get_source_segment(s,n)))
 save('source_excerpts.json',ex)
 save('source_bindings.json',dict(inputs=inputs,source=bind(Path(__file__)),prior_result=bind(PREV/'result.json')))
 summary={};phase={};total=0;clip_summary=[]
 header=['split','clip','frame','phase_mod10','window_count','conditional_known_roles','conditional_free_roles','local_positions','primary_expected_numerator_over1190','full_interior_pattern','uncovered']
 with(P/'all_443876_frame_exposures.csv.gz').open('xb')as raw:
  with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,compresslevel=6)as gz:
   with io.TextIOWrapper(gz,encoding='utf-8',newline='')as text:
    w=csv.writer(text);w.writerow(header)
    for c in clips:
     split=c['split'];name=c['clip'];F=int(c['target_frames']);n=int(c['expected_grid_windows']);last=10*(n-1)
     aggregate=summary.setdefault(split,dict(frames=0,covered=0,uncovered=0,window_memberships=0,known_roles=0,free_roles=0,expected_numerator_sum=0,full_interior_frames=0))
     local_sum=known_sum=free_sum=num_sum=covered=interior_sum=0
     for frame in range(F):
      phase_id=frame%10
      positions=[x for x in range(phase_id,34,10)if 0<=frame-x<=last]
      C=len(positions);free=sum(x>=20 for x in positions);known_roles=C-free;num=7*C+68*free
      interior=positions==list(range(phase_id,34,10));uncovered=C==0
      w.writerow([split,name,frame,phase_id,C,known_roles,free,':'.join(map(str,positions)),num,interior,uncovered])
      local_sum+=C;known_sum+=known_roles;free_sum+=free;num_sum+=num;covered+=bool(C);interior_sum+=interior;total+=1
      a=phase.setdefault((split,phase_id),dict(frames=0,covered_frames=0,primary_numerator_sum=0,interior_frames=0,interior_numerator_values=set()))
      a['frames']+=1;a['covered_frames']+=bool(C);a['primary_numerator_sum']+=num;a['interior_frames']+=interior
      if interior:a['interior_numerator_values'].add(num)
     assert local_sum==34*n and known_sum==20*n and free_sum==14*n and num_sum==1190*n
     assert covered==int(c['stride_grid_union_frames'])
     for k,v in [('frames',F),('covered',covered),('uncovered',F-covered),('window_memberships',local_sum),('known_roles',known_sum),('free_roles',free_sum),('expected_numerator_sum',num_sum),('full_interior_frames',interior_sum)]:aggregate[k]+=v
     clip_summary.append(dict(split=split,clip=name,frames=F,windows=n,covered_frames=covered,full_interior_frames=interior_sum,primary_numerator_sum=num_sum))
 assert total==443876 and (P/'all_443876_frame_exposures.csv.gz').stat().st_size<8<<20
 phase_rows=[]
 for (split,k),v in sorted(phase.items()):
  assert v['interior_numerator_values']==({164}if k<4 else{89})
  phase_rows.append(dict(split=split,phase=k,**{name:value for name,value in v.items()if name!='interior_numerator_values'},
   interior_reference_coefficient=str(Fraction(164 if k<4 else 89,1190))))
 with(P/'all_20_phase_summaries.csv').open('x',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(phase_rows[0]));w.writeheader();w.writerows(phase_rows)
 save('all_468_clip_summary.json',clip_summary)
 save('result.json',dict(status='COMPLETE_FRAME_EXPOSURE_MAP_NOT_CAUSAL_QUALITY_EVIDENCE',frame_rows=total,clip_rows=468,split_totals=summary,
  interior_phase0to3=dict(window_roles=4,known_roles=2,free_roles=2,coefficient='164/1190'),
  interior_phase4to9=dict(window_roles=3,known_roles=2,free_roles=1,coefficient='89/1190'),phase_ratio='164/89',
  integer_conservation='For each clip:sumC=34n,sumKnown=20n,sumFree=14n,sumExpectedNumerator=1190n',
  formal_training_source_contract=dict(full_permutation_each_epoch=True,microbatches=301,updates=151,full_update_samples=256,last_update_samples=68,
   paired_noise_branches_average_not_double_exposure=True,last_group_per_sample_coefficient_ratio='256/68',
   actual_record_ids_in_last_group_and_actual_prefix_draws='NOT_REPLAYED_UNKNOWN_HERE',
   no_global_epoch_mean_or_Adam_influence_claim=True),
  H_STRIDE10_REFERENCE_EXPOSURE_IS_PHASE_UNIFORM=False,
  H_PHASE_ASSOCIATION_ALONE_IDENTIFIES_EXPOSURE_AS_CAUSE=False,
  nonidentification=['Recording grid phase aliases model local position mod10','Evaluation windows stride10 and commits10 preserve phase','True content and edge exposure not randomized','Neither lower error nor lower jerk follows from exposure count without fitting assumptions'],
  decision='Reject reweight/cache/model run from this map alone;phase data association would not isolate cause',
  new_arrays_models_gradients_physical_Q_remote=0,original_quality_and_UNKNOWNs='PRESERVED',analysis_seconds=time.monotonic()-start))
 assert time.monotonic()-start<30
 save('analysis_manifest.json',dict(files=[bind(x)for x in sorted(P.rglob('*'))if x.is_file()]))
 print(json.dumps(dict(status='COMPLETE_EXPOSURE_MAP',frames=total,phase_ratio='164/89',split_totals=summary,compressed_bytes=(P/'all_443876_frame_exposures.csv.gz').stat().st_size)))
if __name__=='__main__':main()
