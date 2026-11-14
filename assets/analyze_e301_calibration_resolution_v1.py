"""Scalar post-hoc resolution diagnosis, never a replacement admission gate."""
from pathlib import Path
import json,math,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e301_multigroup_physical_v1 as p

def main():
    review=p.load('author_review_r2.json');p.require(review['status']=='MULTIGROUP_PHYSICAL_DERIVATIVE_CONTRACT_UNRESOLVED','Original group gate remains unresolved')
    checks=review['physical_directional_derivative_checks'];pairs=[]
    for group in review['passed_group_checks']:
        for direction in ('joint_Adam','B1_activity','B1_centered'):
            coarse=next(x for x in checks if (x['group'],x['direction'],x['resolution'])==(group,direction,'h'));fine=next(x for x in checks if (x['group'],x['direction'],x['resolution'])==(group,direction,'half_h'))
            a=coarse['physical_parameter_dot'];p.require(a==fine['physical_parameter_dot'],'Same complete-map product at both numerical resolutions')
            extrapolated=math.fsum((4*fine['numerical'],-coarse['numerical']))/3
            pairs.append(dict(group=group,direction=direction,physical_parameter_dot=a,coarse_numerical=coarse['numerical'],fine_numerical=fine['numerical'],coarse_error=coarse['error'],fine_error=fine['error'],coarse_to_fine_error_ratio=coarse['error']/fine['error'] if fine['error'] else None,tolerance=coarse['tolerance'],old_coarse_pass=coarse['pass_check'],old_fine_pass=fine['pass_check'],Richardson_extrapolated=extrapolated,extrapolated_error=abs(extrapolated-a),post_hoc_extrapolation_NOT_admission=True,no_verified_error_bound=True))
    old=json.loads((ROOT/'logs/e301_six_full_group_projection_20261014/offline_plan_v1.json').read_bytes());new=json.loads((ROOT/'logs/e301_six_full_group_projection_20261014_r2/offline_plan_v1.json').read_bytes())
    changed=[k for k in old if old[k]!=new[k]];p.require(set(changed)=={'source_binding','material_bindings','gradient_review_path'},'Scientific projection design unchanged through CPU path repair')
    p.require(not (ROOT/'logs/e301_six_full_group_projection_20261014_r2/consumed_v1.json').exists() and not (ROOT/'logs/e301_six_full_group_projection_20261014_r2/six_full_group_displacement.bin').exists() and not (ROOT/'logs/e301_six_full_finite_20261014').exists(),'Unadmitted projection and finite point were not started')
    report=dict(status='POST_HOC_SECOND_ORDER_RESOLUTION_PATTERN_ONLY_NO_PROJECTION_ADMISSION',source_binding=p.snapshot('assets/analyze_e301_calibration_resolution_v1.py')['binding'],review_binding=p.snapshot(p.NS+'/author_review_r2.json')['binding'],scale_pairs=pairs,passed_original_checks=32,original_checks=36,original_failed_checks_preserved=[x for x in checks if not x['pass_check']],Richardson_diagnostic_uses_old_real_outputs_only=True,Richardson_NOT_preregistered_gate=True,new_h_selected=False,tolerance_changed=False,derivative_error_bound_available=False,candidate_created=False,projection_solver_started=False,finite_point_started=False,projection_repair_changed_only_metadata_paths=changed,new_model_calls=0,parameter_updates=0,training_admitted=False)
    binding=p.save('resolution_diagnostic_v1.json',report)
    stop=dict(status='NOT_STARTED_FULL_GROUP_DERIVATIVE_GATE_REJECTED',required_checks=36,passed_checks=32,failed_checks=report['original_failed_checks_preserved'],source_gradient_review_binding=report['review_binding'],resolution_diagnostic_binding=binding,prospective_projection_plan_binding=p.snapshot('logs/e301_six_full_group_projection_20261014_r2/offline_plan_v1.json')['binding'],displacement_created=False,solver_started=False,finite_native_run_started=False,scale_or_weight_search=False,optimizer_updates=0)
    print(json.dumps(dict(status=report['status'],failed_scale_pairs=[x for x in pairs if not x['old_coarse_pass'] or not x['old_fine_pass']],binding=binding,stop_binding=p.save('projection_not_started_v1.json',stop))))

if __name__=='__main__':main()
