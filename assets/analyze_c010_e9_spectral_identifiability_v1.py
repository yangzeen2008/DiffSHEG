"""Bound source and current scalar algebra only: no neural/array execution."""
import ast,csv,hashlib,json,math,time,zipfile
from fractions import Fraction as F
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e9_spectral_identifiability_CPU_20261108_v1'

def bind(path):
 raw=path.read_bytes()
 return dict(path=str(path.relative_to(ROOT)),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def main():
 started=time.perf_counter();OUT.mkdir(exist_ok=False)
 base=ROOT/'logs/c010_e9_field_spectrum_CPU_20261108_v3'
 plan=json.loads((base/'plan.json').read_text());data=json.loads((base/'measurements.json').read_text())
 config=json.loads(Path(plan['original_config']).read_text());protocol=json.loads(Path(plan['original_protocol']).read_text())
 archive=Path(plan['source_archive'])
 assert bind(archive)['sha256']==next(b['sha256'] for b in plan['input_bindings'] if b['path']==str(archive))
 with zipfile.ZipFile(archive) as z:raw=z.read('models/flow_matching.py')
 source=raw.decode();assert hashlib.sha256(raw).hexdigest()==protocol['source_hashes']['models/flow_matching.py']
 tree=ast.parse(source);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FlowMatching')
 functions={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
 excerpts={k:ast.get_source_segment(source,functions[k]) for k in ['training_losses','sample_with_inpaint']}
 # Extract source without importing or executing its numerical functions.
 assert 'xt = (1.0 - t_expand) * x0 + t_expand * x1' in excerpts['training_losses']
 assert 'target_v = x1 - x0' in excerpts['training_losses'] and 'x0_pred = xt - t_expand * model_output' in excerpts['training_losses']
 assert config['fm_sample_steps']==50 and config['fm_solver']=='rk4'
 assert config['fm_transition_blend']==0 and config['fm_rotation_speed_limit_deg']==config['fm_rotation_smoothing_strength']==0
 with (OUT/'bound_source_excerpts.json').open('x') as f:json.dump(dict(archive=bind(archive),flow_source_sha256=hashlib.sha256(raw).hexdigest(),excerpts=excerpts),f,indent=2)
 rows=[]
 from collections import defaultdict
 spectra=defaultdict(list)
 for r in data['fields']:spectra[(r['source'],r['prefix'],r['flow_time'],r['group'])].append(r)
 for key,rs in sorted(spectra.items()):
  rs.sort(key=lambda r:r['frequency_index']);n=rs[0]['free_frames'];tau=key[2]
  assert len(rs)==n
  velocity_mse=math.fsum(r['residual_power'] for r in rs)/n
  delta_error=math.fsum(4*math.sin(math.pi*r['frequency_index']/(2*n))**2*r['residual_power'] for r in rs)/(n-1)
  rows.append(dict(source=key[0],prefix=key[1],flow_time=tau,group=key[3],free_frames=n,
   field_MSE=velocity_mse,bridge_clean_proxy_MSE=tau*tau*velocity_mse,
   bridge_clean_proxy_DC_MSE=tau*tau*rs[0]['residual_power']/n,
   bridge_clean_proxy_AC_MSE=tau*tau*math.fsum(r['residual_power'] for r in rs[1:])/n,
   bridge_clean_proxy_first_frame_difference_MSE=tau*tau*delta_error,
   normalized_first_time_derivative_MSE=tau*tau*delta_error*15**2))
 index={(r['source'],r['prefix'],r['flow_time'],r['group']):r for r in rows}
 contrasts=[]
 for key,low in index.items():
  if key[2]!=.25:continue
  high=index[(key[0],key[1],.75,key[3])]
  contrasts.append(dict(source=key[0],prefix=key[1],group=key[3],
    late_over_early_field_MSE=high['field_MSE']/low['field_MSE'],
    late_over_early_clean_proxy_MSE=high['bridge_clean_proxy_MSE']/low['bridge_clean_proxy_MSE'],
    late_over_early_clean_proxy_AC_MSE=high['bridge_clean_proxy_AC_MSE']/low['bridge_clean_proxy_AC_MSE']))
 # Exact rational counterexample: both measured times have zero error,
 # but an additive time-only field has a nonzero integrated endpoint error.
 # g(t)=((t-1/4)*(t-3/4))**2.
 coefficients=[F(9,256),-F(3,8),F(11,8),-F(2),F(1)]
 def poly(t):return sum(c*t**i for i,c in enumerate(coefficients))
 assert poly(F(1,4))==poly(F(3,4))==0
 integral=sum(c/F(i+1) for i,c in enumerate(coefficients));assert integral>0
 weighted=F(0)
 for step in range(50):
  t=F(50-step,50);h=-F(1,50)
  weighted+=h*(poly(t)+4*poly(t+h/2)+poly(t+h))/6
 assert weighted!=0
 # DCT-II first difference norm identity, plus higher-difference phase ambiguity.
 checks=[]
 def differences(v,order):
  for _ in range(order):v=[v[i+1]-v[i] for i in range(len(v)-1)]
  return v
 for n in (14,34):
  basis=lambda k:[math.sqrt((1 if k==0 else 2)/n)*math.cos(math.pi*(j+.5)*k/n) for j in range(n)]
  u,v=basis(1),basis(3);plus=[a+b for a,b in zip(u,v)];minus=[a-b for a,b in zip(u,v)]
  energy=lambda x:math.fsum(t*t for t in x)
  expected=4*math.sin(math.pi/(2*n))**2+4*math.sin(3*math.pi/(2*n))**2
  assert abs(energy(differences(plus,1))-expected)<1e-12 and abs(energy(differences(minus,1))-expected)<1e-12
  p2,m2=energy(differences(plus,2)),energy(differences(minus,2))
  p3,m3=energy(differences(plus,3)),energy(differences(minus,3))
  assert abs(p2-m2)>1e-12 and abs(p3-m3)>1e-12
  checks.append(dict(frames=n,same_DCT_powers=True,same_first_difference_energy=expected,
    second_difference_energy_plus=p2,second_difference_energy_minus=m2,
    third_difference_energy_plus=p3,third_difference_energy_minus=m3))
 with (OUT/'bridge_proxy_summary.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 result=dict(status='COMPLETE_SOURCE_SCALAR_IDENTIFIABILITY_NOT_MODEL_OR_QUALITY',
  input_bindings=[bind(base/'measurements.json'),bind(base/'plan.json'),bind(Path(plan['original_config'])),bind(Path(plan['original_protocol'])),bind(archive)],
  source_facts=dict(clean_at_t0=True,noise_at_t1=True,target='noise-clean',clean_proxy='xt-t*v',sampler='RK4 descending1to0',steps=50,roots_per_window=200,release_blend=0,rotation_repair_disabled=True),
  derived_identity='clean_proxy-clean = -t*(predicted_field-target_field) on original bridge; powers/MSE multiply by t^2',
  proxy_rows=rows,paired_time_contrasts=contrasts,
  endpoint_unidentifiability_counterexample=dict(polynomial_coefficients=[str(v) for v in coefficients],zeros=['1/4','3/4'],integral=str(integral),rk4_50_endpoint_shift_per_unit_coefficient=str(weighted),same_measured_errors_but_distinct_endpoints=True,not_actual_neural_field=True),
  first_difference_identity_and_higher_difference_phase_counterexamples=checks,
  risks=['Conditional bridge target includes irreducible conditional variance; sample residual is not identified avoidable bias',
   'x0 proxy is a bridge-only denoising estimate, not an actual50-step sample',
   'Prefix conditions use different temporal supports; no prefix causal comparison',
   'Normalized grouped powers do not retain per-coordinate physical weights, SO3/FK geometry or jerk phase',
   'No error sign or accumulation measured along actual RK4 stages'],
  new_model_calls=0,new_quality_measurements=0,optimizer_or_backward=0,elapsed_seconds=time.perf_counter()-started)
 with (OUT/'result.json').open('x') as f:json.dump(result,f,indent=2)
 print(json.dumps(dict(status=result['status'],proxy_rows=len(rows),counterexample_integral=str(integral),phase_counterexamples=checks,all_motion_contrasts=[r for r in contrasts if r['group']=='all_motion'])))

if __name__=='__main__':main()
