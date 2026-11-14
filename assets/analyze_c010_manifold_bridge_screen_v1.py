"""Analytic same-axis geometry screen; no motion arrays or neural code."""
import hashlib,json,math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_manifold_bridge_screen_CPU_20261108_v1'

def principal(angle):return math.atan2(math.sin(angle),math.cos(angle))
def angle_distance(a,b):return abs(principal(a-b))

def main():
 OUT.mkdir(exist_ok=False)
 cases=[]
 for clean_deg,noise_deg in [(170,-170),(-10,20),(0,370)]:
  a,b=map(math.radians,(clean_deg,noise_deg));omega=principal(b-a)
  grid=[]
  for i in range(17):
   t=i/16;euclidean=(1-t)*a+t*b;lift=a+t*omega
   grid.append(dict(t=t,old_lift_deg=math.degrees(euclidean),geodesic_lift_deg=math.degrees(lift),
    geodesic_principal_deg=math.degrees(principal(lift)),
    physical_path_difference_deg=math.degrees(angle_distance(euclidean,lift))))
  assert angle_distance(a,a+0*omega)<1e-12 and angle_distance(b,a+omega)<1e-12
  cases.append(dict(clean_endpoint_deg=clean_deg,original_noise_lift_deg=noise_deg,
   identical_physical_endpoints=True,old_chart_length_deg=abs(noise_deg-clean_deg),shortest_rotation_length_deg=abs(math.degrees(omega)),
   lifted_geodesic_noise_endpoint_deg=math.degrees(a+omega),grid=grid))
 assert abs(cases[0]['grid'][8]['physical_path_difference_deg']-180)<1e-10
 assert max(r['physical_path_difference_deg'] for r in cases[1]['grid'])<1e-10
 # For phi=(0,0,a), Jr^T Jr has parallel eigenvalue1 and repeated
 # perpendicular eigenvalue[2*sin(a/2)/a]^2. This is not a constant std^2 metric.
 metric=[]
 for a in (0.,math.pi/2,math.pi,2*math.pi):
  perp=1. if a==0 else (2*math.sin(a/2)/a)**2
  metric.append(dict(axis_angle_norm=a,parallel_eigenvalue=1.,perpendicular_eigenvalue=perp))
 assert abs(metric[2]['perpendicular_eigenvalue']-4/math.pi**2)<1e-15
 assert metric[3]['perpendicular_eigenvalue']<1e-30
 result=dict(status='COMPLETE_PRIMARY_METHOD_ADAPTATION_AND_ANALYTIC_SCREEN_NOT_QUALITY',
  synthetic_geometry_cases=cases,pullback_metric_examples=metric,
  derived_project_relations=dict(phi='mu+S*z',old_physical_body_velocity='Jr(phi)*S*zdot',
   same_physical_source_prior='Exp(mu+S*Z), Z~N(0,I); not a Haar replacement',
   geodesic_clean_to_noise='R_clean*Exp(t*Log(R_clean^T*R_noise))',
   project_time='t=0 clean; t=1 noise; reverse integration',
   conditional_body_target='Log(R_clean^T*R_noise)',
   local_coordinate_field='S^{-1}*Jr(phi)^{-1}*omega where valid',
   local_pullback_metric='S^T*Jr(phi)^T*Jr(phi)*S'),
  decisions=dict(drop_in_loss_replacement=False,E9_training_admitted=False,matched_source_input_geometry_readback_worthwhile=True),
  new_model_calls=0,new_motion_or_noise_payload_reads=0,new_quality_measurements=0)
 with (OUT/'analytic_result.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
 print(json.dumps(dict(status=result['status'],same_axis_near_cut_midpoint_gap_deg=cases[0]['grid'][8]['physical_path_difference_deg'],small_same_axis_max_gap=max(r['physical_path_difference_deg'] for r in cases[1]['grid']),metric_at_pi=metric[2],model_calls=0)))

if __name__=='__main__':main()
