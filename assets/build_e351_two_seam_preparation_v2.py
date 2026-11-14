# -*- coding: utf-8 -*-
"""Freeze a two-seam variant of the measured E349 path, without running CUDA."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
NS='logs/e351_two_seam_preparation_20261018_r2';OUT=ROOT/NS
SOURCE='assets/build_e351_two_seam_preparation_v2.py'
PROBE='assets/probe_e351_two_seam_v2.py';AUDIT='assets/audit_e351_two_seam_v2.py'
COORD='logs/run_e351_two_seam_pipeline_20261018_v2.py';START='assets/start_e351_two_seam_v2.py'
STREAM='assets/seam_parameter_review_e351_v2.py';SCALAR='assets/seam_scalar_e351_v1.py'
def read(path):return json.loads((ROOT/path).read_bytes())
def write_source(path,text):
    ast.parse(text)
    with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    with (OUT/name).open('xb') as f:f.write(raw)
    return common.snapshot(NS+'/'+name)['binding']
def replace(text,old,new):
    common.require(old in text,'Expected baseline fragment: '+old[:80]);return text.replace(old,new)

def main():
    common.framework_free();common.require(not OUT.exists(),'Fresh two-seam CPU preparation')
    old=read('logs/e349_three_scalar_pilot_20261018/protocol_v1.json');actual=read('logs/e349_three_scalar_pilot_20261018/execution_result_20261018_v1.json')
    info=read(actual['parameter_information_manifest_binding']['path']);analysis=read('logs/e350_current_gradient_information_20261018/execution_summary_20261018_v1.json');coverage=read(analysis['derivative_coverage_binding']['path'])
    common.require(actual['original_resources_closed'] and info['current_gradient_anchor_hash']==analysis['current_anchor_hash']==old['temporary_anchor_hash'],'Only the accepted current-anchor maps')
    texts={}
    gpu=(ROOT/'assets/probe_e349_three_scalar_pilot_v1.py').read_text('utf8')
    gpu=gpu[:gpu.index('def prepare():')]+gpu[gpu.index('def check(protocol):'):]
    swaps=[('probe_e349_three_scalar_pilot_v1','probe_e351_two_seam_v2'),('logs/e349_three_scalar_pilot_20261018',NS),('pilot_scalar_e349_v1','seam_scalar_e351_v1'),('THREE_E346_SCALAR_PARAMETER_VJPS_AND_CPU_TOTAL_900_SECONDS','TWO_E346_SEAM_PARAMETER_VJPS_AND_CPU_TOTAL_900_SECONDS'),('COMPLETE_THREE_E346_SCALAR_PARAMETER_VJPS_ZERO_UPDATE','COMPLETE_TWO_E346_SEAM_PARAMETER_VJPS_ZERO_UPDATE'),('FAIL_THREE_E346_SCALAR_PARAMETER_VJPS_ZERO_UPDATE','FAIL_TWO_E346_SEAM_PARAMETER_VJPS_ZERO_UPDATE'),("['right_finger0_10_energy','mouth_reconstruction_interior','left_finger_pose_interior']","['mouth_reconstruction_seam','left_finger_pose_seam']"),('[True,True,False]','[True,False]'),("protocol['parameter_VJPs']==3","protocol['parameter_VJPs']==2"),("protocol['field_cap']==4000","protocol['field_cap']==3200"),("protocol['expected_raw_arrays']==32","protocol['expected_raw_arrays']==30"),("protocol['map_export_bytes']==4<<30","protocol['map_export_bytes']==3<<30"),("protocol['expected_map_bytes']==3745013376","protocol['expected_map_bytes']==2496675584"),('all(x==4000 for x in calls.values()) and len(maps)==3 and len(raw)==32','all(x==3200 for x in calls.values()) and len(maps)==2 and len(raw)==30'),('parameter_VJPs=3,unique_parameter_metrics=3','parameter_VJPs=2,unique_parameter_metrics=2'),("    if args==['--prepare']:prepare()\n    elif args==['--run']:","    if args==['--run']:"),('Exact three ordered E346 scalars and release order','Exact two ordered E346 seam scalars and release order'),('Three-map shared15min diagnostic','Two-map shared15min diagnostic'),('three E346 scalar VJPs','two E346 seam VJPs'),('Every exact4000 fields, three complete maps and32 raw arrays','Every exact3200 fields, two complete maps and30 raw arrays'),('DESCRIBE_ONLY_THREE_FACE_FLOOR_PARAMETER_VJPS','DESCRIBE_ONLY_TWO_SEAM_PARAMETER_VJPS')]
    for a,b in swaps:gpu=replace(gpu,a,b)
    texts[PROBE]=gpu
    stream=(ROOT/'assets/scalar_parameter_review_e349_v1.py').read_text('utf8')
    for a,b in [('len(inputs)==51','len(inputs)==53'),('range(3)','range(5)'),('np.zeros((51,3))','np.zeros((53,5))'),('np.empty((51,n)','np.empty((53,n)'),('51*coordinates*8','53*coordinates*8'),('cross.shape==(48,3) and H.shape==(3,3)','cross.shape==(48,5) and H.shape==(5,5)'),('fixed48_plus_current3_coordinate_Gram','fixed48_plus_current5_coordinate_Gram'),('new3_are_covectors_at_E346','new5_are_covectors_at_E346'),('Fixed raw48 and three new full covectors','Fixed raw48 and five same-anchor complete covectors'),('Fixed48/current3 coordinate block shapes','Fixed48/current5 coordinate block shapes'),('exact51-file EOF','exact53-file EOF'),('Every51 full SHA','Every53 full SHA')]:stream=replace(stream,a,b)
    stream=replace(stream,"len({x['binding']['path'] for x in inputs})==51","len({x['binding']['path'] for x in inputs})==53")
    texts[STREAM]=stream
    for src,dst in [('logs/run_e349_three_scalar_pilot_pipeline_20261018_v1.py',COORD),('assets/start_e349_three_scalar_pilot_v1.py',START)]:
        text=(ROOT/src).read_text('utf8')
        for a,b in [('probe_e349_three_scalar_pilot_v1','probe_e351_two_seam_v2'),('run_e349_three_scalar_pilot_pipeline_20261018_v1','run_e351_two_seam_pipeline_20261018_v2'),('start_e349_three_scalar_pilot_v1','start_e351_two_seam_v2'),('audit_e349_three_scalar_pilot_v1','audit_e351_two_seam_v2'),('THREE_E346_SCALAR_PARAMETER_VJPS_AND_CPU_TOTAL_900_SECONDS','TWO_E346_SEAM_PARAMETER_VJPS_AND_CPU_TOTAL_900_SECONDS'),('PASS_THREE_SCALAR_STARTUP_CHECKS_GPU_NOT_STARTED','PASS_TWO_SEAM_STARTUP_CHECKS_GPU_NOT_STARTED'),('PASS_THREE_E346_SCALAR_PARAMETER_GPU_AND_CPU_WITHIN_900_SECONDS','PASS_TWO_E346_SEAM_PARAMETER_GPU_AND_CPU_WITHIN_900_SECONDS'),('THREE_E346_SCALAR_PARAMETER_PIPELINE_STOP','TWO_E346_SEAM_PARAMETER_PIPELINE_STOP'),('PASS_THREE_E346_SCALAR_PARAMETER_MAPS_FULL_CPU_REVIEW','PASS_FIVE_E346_COVECTORS_AND_TWO_SUPPORT_RECOVERIES_CPU_REVIEW'),('PASS_THREE_E346_SCALAR_EXECUTOR_CPU_PREFLIGHT','PASS_TWO_E346_SEAM_EXECUTOR_CPU_PREFLIGHT'),('PASS_THREE_SCALAR_PILOT_ROOT_AND_HANDLE_CLOSED','PASS_TWO_SEAM_ROOT_AND_HANDLE_CLOSED'),('THREE_SCALAR_PILOT_ROOT_STOP','TWO_SEAM_ROOT_STOP'),("review['new_current_anchor_parameter_covectors']==3","review['new_current_anchor_parameter_covectors']==2"),("review['all51_full_input_SHAs_verified']","review['all53_full_input_SHAs_verified']"),("physical['three_scalars_checked']","physical['two_scalars_checked']"),("physical['three_full11520_output_normals_checked']","physical['two_full11520_output_normals_checked']"),("plan['expected_full_files']==51","plan['expected_full_files']==53"),('63665227392','66161902976'),('collector_field_calls=4000','collector_field_calls=3200'),('maximum_parameter_VJPs=3','maximum_parameter_VJPs=2'),('new_parameter_VJPs=3 if','new_parameter_VJPs=2 if'),('all51','all53'),('full51','full53'),('CPU51-file','CPU53-file'),('three-scalar','two-seam'),('three scalar','two seam'),('three-scalar','two-seam'),('three actual','two actual'),('E349','E351')]:
            if a in text:text=text.replace(a,b)
        texts[dst]=text.replace('current_anchor_parameter_VJPs_not_measured','new_case_parameter_VJPs_not_measured')
    # Verify reused export/restoration and native lifecycle blocks byte-for-byte.
    baseline=(ROOT/'assets/probe_e349_three_scalar_pilot_v1.py').read_text('utf8')
    for begin,end in [('    def export_gradient(', '    def run_phase('),("                require(digest(model.state_dict())==anchor_hash",'    for label,cls in')]:
        common.require(gpu[gpu.index(begin):gpu.index(end,gpu.index(begin))]==baseline[baseline.index(begin):baseline.index(end,baseline.index(begin))],'Unchanged real export and restoration block')
    for path,text in texts.items():write_source(path,text)
    # New review code is authored separately; every required source must exist now.
    source_paths=list(dict.fromkeys([x['binding']['path'] for x in old['sources']]+list(texts)+[AUDIT,SCALAR,SOURCE]))
    sources=[common.snapshot(x) for x in source_paths]
    normal_path=next(x['binding']['path'] for x in old['materials'] if x['role']=='normal_manifest');normal=read(normal_path)
    labels=['mouth_reconstruction_seam','left_finger_pose_seam'];metrics=coverage['conditional_two_seam_closure']['metrics'];specs=[]
    for label,key in zip(labels,metrics):
        index=normal['normal_order'].index(key);row=normal['rows'][index];specs.append(dict(label=label,metric=key,normal_index=index,scalar_value=row['scalar_value'],representation=row['representation'],normal_sha256=row['output_normal_sha256']))
    materials=[x for x in old['materials'] if x['role']!='pilot_requirements']
    for role,path in [('existing_current3',actual['parameter_information_manifest_binding']['path']),('E350_coverage',analysis['derivative_coverage_binding']['path']),('support_plan','logs/e347_remaining26_attribution_20261018_r2/missing_same_anchor_derivative_expressions_CPU_plan_v1.json')]:materials.append(dict(role=role,**common.snapshot(path)))
    for row in sources+materials+old['protected']:
        if row['binding']['bytes']<4<<20:common.verify(dict(binding=row['binding'],identity=row['identity']))
        else:common.require(common.identity(common.plain(ROOT/row['binding']['path']))==row['identity'],'Large original input identity; full SHA again only during authorized actual case')
    OUT.mkdir()
    protection=dict(status='ORIGINAL_ALL173_CAPS_AND1440_FLOORS_PLUS_UPPER_MANDATORY_NOT_FULL_LINEAR_PROTECTION',current_quality_passed=147,current_quality_total=173,current_parameter_derivative_coverage=3,conditional_coverage_after_exact_two_seams=7,conditional_failed_derivative_coverage=6,conditional_passing_derivative_coverage=1,conditional_unmeasured_failed=20,conditional_unmeasured_passing=146,original_coverage_binding=analysis['derivative_coverage_binding'],quality_requirements_binding=next(x['binding'] for x in materials if x['role']=='quality_requirements'),full_floor_requirements_binding=next(x['binding'] for x in materials if x['role']=='full_floors'),all_original_caps_unchanged=True,no_quality_tolerance_relaxation=True,no_parameter_finite_difference_evidence_at_current_anchor=True,
        derivative_protection='Only the five measured current scalar covectors and two exact weighted support recoveries may supply same-anchor linear rows. Old48 remain fixed directions, never current guard gradients. The other166 original metrics have no measured same-anchor parameter derivative after this batch.',
        finite_acceptance_protection='For any separately authorized future point, evaluate all173 strict native caps against min(original B1, original CFM), all1440 physical floors and existential upper using original physical code. Reject a point on any violation, missing/nonfinite value, anchor/source mismatch, resource failure or incomplete review. Do not substitute three/seven rows, reduced totals, fitted error margins or linear predictions for actual full acceptance.',
        gating='This acquisition case cannot solve, export or evaluate any corrected parameter point. A future correction needs a separate concrete guard strategy for the166 gaps and finite-response uncertainty; this document does not supply or authorize that solution.',
        cannot_claim_no_regression_during_unmeasured_step=True,new_parameter_point_authorized=False,new_correction_solve_authorized=False,training_authorized=False)
    protection_binding=save('all173_protection_and_remaining_gaps_v1.json',protection)
    protocol=dict(old,status='PREPARED_TWO_E346_SEAM_VJPS_CPU_ONLY',sources=sources,materials=materials,metric_specs=specs,metric_order=labels,VJP_order=labels,VJP_retain_graph=[True,False],parameter_VJPs=2,unique_parameter_metrics=2,field_cap=3200,expected_actual_field_calls=3200,map_export_bytes=3<<30,expected_raw_arrays=30,expected_complete_parameter_files=2,expected_map_bytes=2496675584,existing_current3_maps=info['current3_maps'],existing_current3_metrics=info['current3_metrics'],protection_plan_binding=protection_binding,selection_rule='Only mouth reconstruction seam and left-finger pose seam at the unchanged E346 anchor; use measured current3 plus these2 for two weighted full-support derivatives.',prospective_scope='One prospective900sec case, two forwards plus two real parameter VJPs, full53-file CPU review and original cleanup. No current case GPU authorization, later metrics, correction solve, new point, update or training.')
    binding=save('protocol_v1.json',protocol)
    print(json.dumps(dict(status=protocol['status'],binding=binding,new_GPU_calls=0)),flush=True)

if __name__=='__main__':main()
