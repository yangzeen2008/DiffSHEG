# -*- coding: utf-8 -*-
"""Independent NumPy face temporal decomposition on existing raw outputs."""
from pathlib import Path
import ast,json,math,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
OUT=ROOT/'logs/e309_region_restoration_20261015';SOURCE='assets/analyze_e309_face_temporal_v1.py'
PATHS={
 'bank':'bvh_output/root_motion_validation/principal_v5_temporalA/rollout_component_diagnostic_v1/base_e162/base_e161/inputs.npz',
 'raw_before':'logs/e302_six_full_finite_20261014/finite_point_outputs_v1.npz',
 'raw_after':'logs/e307_cached_baseline_point_20261015/finite_point_outputs_v1.npz',
 'raw_original':'logs/e296_finite_points_20261014/finite_point_outputs_v1.npz',
 'metrics_before':'logs/e302_six_full_finite_20261014/metrics_native_v1.json',
 'metrics_after':'logs/e308_saved_restoration_output_20261015/metrics_native_v1.json',
 'metrics_original':'logs/e296_finite_points_20261014/metrics_native_v1.json',
 'channels':'utils/deployment_contract.py','objective':'utils/rollout_objectives.py',
 'protocol_after':'logs/e307_cached_baseline_point_20261015/protocol_v1.json',
 'review_after':'logs/e308_saved_restoration_output_20261015/author_review_v1.json',
 'receipt_before':'logs/e302_nested_physical_20261014_r2/delivery_receipt_v1.json',
 'receipt_original':'logs/e296_finite_points_20261014/delivery_receipt_v1.json'}
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
 with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,sort_keys=True,allow_nan=False)
 return c.snapshot(OUT/name)['binding']
def prepare():
 c.framework_free();rows={k:c.snapshot(v) for k,v in PATHS.items()};c.require(sum(x['binding']['bytes'] for x in rows.values())<8<<20,'Small existing raw outputs and bank only')
 save('face_protocol_v1.json',dict(source=c.snapshot(SOURCE),inputs=rows,CPU_seconds=120,dt=1/15,seams=[30,40,50],numerical_check_relative_tolerance=1e-12,numerical_check_absolute_tolerance=1e-8,scientific_gate_tolerance=0,new_GPU_calls=0,new_VJPs=0,new_updates=0))
 print('PREPARED_EXISTING_RAW_FACE_CPU_ANALYSIS')
def main():
 c.framework_free();start=time.monotonic();protocol=read(OUT/'face_protocol_v1.json');c.verify(protocol['source'])
 def budget():c.require(time.monotonic()-start<protocol['CPU_seconds'],'Bounded CPU face analysis')
 save('face_run_consumed_v1.json',dict(source_binding=protocol['source']['binding'],new_GPU_calls=0))
 for row in protocol['inputs'].values():c.verify(row,budget)
 rows=protocol['inputs'];bindings={k:x['binding'] for k,x in rows.items()};paths={k:ROOT/x['path'] for k,x in bindings.items()}
 for role,receipt in [('raw_before','receipt_before'),('metrics_before','receipt_before'),('raw_original','receipt_original'),('metrics_original','receipt_original')]:
  c.require(bindings[role] in read(paths[receipt])['bindings'],'Original raw/metrics publication binding')
 after=read(paths['review_after']);c.require(bindings['raw_after']==after['raw_binding'],'Already reviewed saved output')
 prior=read(paths['protocol_after']);bank=next(x['binding'] for x in prior['materials'] if x['role']=='bank');c.require(bindings['bank']==bank,'Same GT and scaling bank')
 for label in ['channels','objective']:
  c.require(bindings[label] in [x['binding'] for x in prior['sources']],'Same original face-channel and derivative source')
 tree=ast.parse(paths['channels'].read_bytes());channels=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FACIAL_CHANNELS' for t in n.targets))
 c.require(len(channels)==51,'Original51 face channels');groups={'face':list(range(51)),'mouth_jaw':[i for i,n in enumerate(channels) if n.startswith(('mouth','jaw'))]};groups['other_face']=[i for i in range(51) if i not in groups['mouth_jaw']]
 sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
 with np.load(paths['bank'],allow_pickle=False) as z:gt=z['gt_normalized'][0,:60][None].astype(np.float64);mean=z['face_mean'].astype(np.float64);std=z['face_std'].astype(np.float64)
 with np.load(paths['raw_before'],allow_pickle=False) as z:before=z['six_full_group_proposed_point'].copy();baseline_before=z['baseline_B1'].copy()
 with np.load(paths['raw_after'],allow_pickle=False) as z:c.require(z.files==['restored_proposed_point'],'Only one actual saved corrected point');after_raw=z['restored_proposed_point'].copy()
 with np.load(paths['raw_original'],allow_pickle=False) as z:baseline=z['baseline_B1'].copy();cfm=z['CFM_proposed_point'].copy()
 c.require(np.array_equal(baseline,baseline_before),'Exact reused baseline raw')
 raw={'B1':baseline,'CFM':cfm,'before':before,'after':after_raw}
 oldmetrics=read(paths['metrics_original'])['metrics'];metrics={'B1':oldmetrics['baseline_B1'],'CFM':oldmetrics['CFM_proposed_point'],'before':read(paths['metrics_before'])['metrics']['six_full_group_proposed_point'],'after':read(paths['metrics_after'])['metrics']['restored_proposed_point']}
 target=gt[...,141:]*std+mean;dt=protocol['dt'];checks=[];result=[];activity=[]
 def derivatives(face):
  values=[face]
  for _ in range(3):values.append(np.diff(values[-1],axis=1)/dt)
  return values
 truth=derivatives(target)
 for point,arr in raw.items():
  budget();c.require(arr.shape==(1,60,192) and arr.dtype==np.float64 and np.isfinite(arr).all(),'Original finite physical output')
  face=arr[...,141:]*std+mean;pred=derivatives(face)
  for g,ids in groups.items():
   variance=float(np.square(face[:,:,ids]-face[:,:,ids].mean(axis=1,keepdims=True)).mean());amp=math.sqrt(variance);expected=metrics[point]['full_unit_amplitude']['prediction']['face_temporal_std_coefficients'][g]
   c.require(math.isclose(amp,expected,rel_tol=1e-12,abs_tol=1e-14),'Independent full face amplitude')
   activity.append(dict(point=point,group=g,variance=variance,amplitude=amp))
  for order,(prediction,target_d) in enumerate(zip(pred,truth)):
   endpoints=np.arange(order,60);seam=np.zeros(endpoints.shape,dtype=bool)
   for b in protocol['seams']:seam|=(endpoints==b) if order==0 else ((endpoints-order<b)&(endpoints>=b))
   masks={'full':np.ones_like(seam),'seam':seam,'interior':~seam};component=['face_reconstruction','face_velocity','face_acceleration','face_jerk'][order]
   for scope,mask in masks.items():
    for g,ids in groups.items():
     x=prediction[:,mask][:,:,ids];y=target_d[:,mask][:,:,ids];Ep=float(np.square(x).mean());Et=float(np.square(y).mean());C=float((x*y).mean());E=float(np.square(x-y).mean());expected=metrics[point]['component_mse'][component][scope][g]
     c.require(math.isclose(E,expected,rel_tol=protocol['numerical_check_relative_tolerance'],abs_tol=protocol['numerical_check_absolute_tolerance']),'Independent NumPy face metric agreement')
     error=abs(E-Ep-Et+2*C);c.require(error<=1e-8+1e-12*max(E,Ep,Et),'Energy/alignment identity')
     checks.append(abs(E-expected));result.append(dict(point=point,component=component,scope=scope,group=g,endpoints=int(mask.sum()),prediction_energy=Ep,target_energy=Et,alignment_cross_term=C,error_energy=E,normalized_alignment=C/math.sqrt(Ep*Et) if Ep*Et else None,identity_error=error))
 index={(x['point'],x['component'],x['scope'],x['group']):x for x in result};changes=[]
 for x in result:
  if x['point']!='after':continue
  y=index[('before',x['component'],x['scope'],x['group'])];deltaE=x['error_energy']-y['error_energy'];deltaP=x['prediction_energy']-y['prediction_energy'];alignment=-2*(x['alignment_cross_term']-y['alignment_cross_term'])
  c.require(math.isclose(deltaE,deltaP+alignment,rel_tol=1e-10,abs_tol=1e-8),'Error-change decomposition')
  changes.append(dict(component=x['component'],scope=x['scope'],group=x['group'],before_error=y['error_energy'],after_error=x['error_energy'],error_change=deltaE,prediction_energy_change=deltaP,alignment_contribution=alignment,prediction_energy_decreased=deltaP<0,error_increased=deltaE>0))
 budget();report=dict(status='PASS_EXISTING_RAW_FACE_TEMPORAL_DECOMPOSITION',protocol_binding=c.snapshot(OUT/'face_protocol_v1.json')['binding'],metric_checks=len(checks),maximum_metric_absolute_error=max(checks),amplitude_checks=len(activity),rows=result,activity=activity,changes=changes,
  target_matching_decomposition_not_audio_lipsync_proof=True,original_candidate_STOP_retained=True,new_GPU_calls=0,new_VJPs=0,new_solutions=0,new_updates=0,CPU_seconds=time.monotonic()-start)
 print(json.dumps(dict(status=report['status'],checks=len(checks),binding=save('face_analysis_v1.json',report))))
if __name__=='__main__':
 if sys.argv[1:]==['--prepare']:prepare()
 elif sys.argv[1:]==['--run']:main()
 else:print('DESCRIBE_ONLY_CPU_SAVED_RAW')
