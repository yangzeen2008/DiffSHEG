# -*- coding: utf-8 -*-
"""Freeze exactly two right-finger pose scalar pullbacks; CPU preparation only."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
NS='logs/e354_right_pose_preparation_20261018';OUT=ROOT/NS
SOURCE='assets/build_e354_right_pose_preparation_v1.py'
PROBE='assets/probe_e354_right_pose_v1.py';AUDIT='assets/audit_e354_right_pose_v1.py'
STREAM='assets/right_pose_parameter_review_e354_v1.py';SCALAR='assets/right_pose_scalar_e354_v1.py'
COORD='logs/run_e354_right_pose_pipeline_20261018_v1.py';START='assets/start_e354_right_pose_v1.py'
OLD='logs/e351_two_seam_preparation_20261018_r2/'
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    with (OUT/name).open('xb') as f:f.write(raw)
    return common.snapshot(NS+'/'+name)['binding']
def change(text,old,new):
    common.require(old in text,'Required baseline fragment '+old[:90]);return text.replace(old,new)
def write(path,text):
    ast.parse(text)
    with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
def rename(text):
    for old,new in [('probe_e351_two_seam_v2','probe_e354_right_pose_v1'),('audit_e351_two_seam_v2','audit_e354_right_pose_v1'),('run_e351_two_seam_pipeline_20261018_v2','run_e354_right_pose_pipeline_20261018_v1'),('start_e351_two_seam_v2','start_e354_right_pose_v1'),('seam_parameter_review_e351_v2','right_pose_parameter_review_e354_v1'),('seam_scalar_e351_v1','right_pose_scalar_e354_v1'),('TWO_E346_SEAM','TWO_E346_RIGHT_POSE'),('TWO_SEAM','TWO_RIGHT_POSE'),('TWO_E346_SEAM','TWO_E346_RIGHT_POSE'),('PASS_FIVE_E346_COVECTORS_AND_TWO_SUPPORT_RECOVERIES_CPU_REVIEW','PASS_SEVEN_E346_COVECTORS_AND_THREE_SUPPORT_RECOVERIES_CPU_REVIEW'),(OLD[:-1],NS),('all53','all55'),('full53','full55'),('full53','full55'),('CPU53-file','CPU55-file'),('complete53-file','complete55-file'),('two-seam','two-right-pose'),('E351','E354')]:text=text.replace(old,new)
    return text

def main():
    common.framework_free();common.require(not OUT.exists(),'Fresh right-finger pose CPU preparation')
    old=read(OLD+'protocol_v1.json');actual=read(OLD+'execution_result_20261018_v1.json');info=read(actual['parameter_information_manifest_binding']['path']);req_path='logs/e353_constraint_protection_20261018/next_two_right_pose_CPU_preparation_requirements_v1.json';req=read(req_path)
    common.require(actual['original_resources_closed'] and actual['current_direct_parameter_covectors']==5 and actual['current_original_metric_derivative_coverage_after']==7 and req['current_anchor_hash']==info['current_gradient_anchor_hash']==old['temporary_anchor_hash'],'Only accepted five current direct maps and exact E346 anchor')
    labels=['right_finger_pose_seam','right_finger_pose_interior'];metrics=req['metric_order'];texts={}
    gpu=rename((ROOT/'assets/probe_e351_two_seam_v2.py').read_text('utf8'));gpu=change(gpu,"['mouth_reconstruction_seam','left_finger_pose_seam']",repr(labels));texts[PROBE]=gpu
    # Only map count/dimensions change in the full-coordinate streaming routine.
    stream=(ROOT/'assets/seam_parameter_review_e351_v2.py').read_text('utf8')
    for a,b in [('len(inputs)==53','len(inputs)==55'),("len({x['binding']['path'] for x in inputs})==53","len({x['binding']['path'] for x in inputs})==55"),('range(5)','range(7)'),('np.zeros((53,5))','np.zeros((55,7))'),('np.empty((53,n)','np.empty((55,n)'),('53*coordinates*8','55*coordinates*8'),('cross.shape==(48,5) and H.shape==(5,5)','cross.shape==(48,7) and H.shape==(7,7)'),('fixed48_plus_current5','fixed48_plus_current7'),('new5_are_covectors','new7_are_covectors'),('five same-anchor','seven same-anchor'),('current5 coordinate','current7 coordinate'),('exact53-file','exact55-file'),('Every53','Every55')]:stream=change(stream,a,b)
    stream_tree=ast.parse(stream);body=next(x for x in stream_tree.body if isinstance(x,ast.FunctionDef) and x.name=='stream');numbers=[x.value for x in ast.walk(body) if isinstance(x,ast.Constant) and type(x.value) is int]
    common.require(53 not in numbers and "len(inputs)==55 and len({x['binding']['path'] for x in inputs})==55" in stream and 'np.zeros((55,7))' in stream and 'range(7)' in stream,'All stream counts and seven-current product dimensions updated together before freezing')
    texts[STREAM]=stream
    for src,dst in [('logs/run_e351_two_seam_pipeline_20261018_v2.py',COORD),('assets/start_e351_two_seam_v2.py',START)]:
        text=rename((ROOT/src).read_text('utf8'));text=text.replace('66161902976','68658578560').replace("plan['expected_full_files']==53","plan['expected_full_files']==55");texts[dst]=text
    # Adapt the already measured physical startup/full-coordinate CPU reviewer.
    cpu=rename((ROOT/'assets/audit_e351_two_seam_v2.py').read_text('utf8'))
    swaps=[('existing_current3','existing_current5'),("existing['current3_maps']","existing['current5_maps']"),("existing['current3_Gram']","existing['current5_Gram']"),("existing['fixed48_to_current3_inner_products']","existing['fixed48_to_current5_inner_products']"),('len(existing)==3','len(existing)==5'),("for metric in ('component_mse/face_reconstruction/full/mouth_jaw','component_mse/gesture_pose/full/left_fingers'):","for metric in ('component_mse/gesture_pose/full/right_fingers',):"),('TWO_FULL_SUPPORT_IDENTITIES_CPU','ONE_FULL_SUPPORT_IDENTITY_CPU'),('expected_full_files=53','expected_full_files=55'),('expected_full_stream_bytes=66161902976','expected_full_stream_bytes=68658578560'),('FROZEN_FIXED48_CURRENT5_FULL53_FILE_REVIEW_AND_TWO_RECOVERIES','FROZEN_FIXED48_CURRENT7_FULL55_FILE_REVIEW_AND_THREE_RECOVERIES'),('H=products[48:53]','H=products[48:55]'),('H[:3,:3]','H[:5,:5]'),('cross[:,:3]','cross[:,:5]'),('full reread reproduces E349 geometry','full reread reproduces E351 geometry'),("W=np.vstack([np.eye(5),[0.,.95,0.,.05,0.],[0.,0.,.95,0.,.05]])","W=np.vstack([np.eye(7),[0.,.95,0.,.05,0.,0.,0.],[0.,0.,.95,0.,.05,0.,0.],[0.,0.,0.,0.,0.,.05,.95]])"),("metrics=existing['current3_metrics']+[x['metric'] for x in protocol['metric_specs']]+['component_mse/face_reconstruction/full/mouth_jaw','component_mse/gesture_pose/full/left_fingers']","metrics=protocol['existing_current5_metrics']+[x['metric'] for x in protocol['metric_specs']]+['component_mse/face_reconstruction/full/mouth_jaw','component_mse/gesture_pose/full/left_fingers','component_mse/gesture_pose/full/right_fingers']"),("==metrics[-2:]","==metrics[-1:]"),('fixed48_current5_and_recovered7_information_v1.json','fixed48_current7_and_recovered10_information_v1.json'),('ACTUAL_CURRENT5_COVECTORS_TWO_WEIGHTED_FULL_SUPPORT_DERIVATIVES','ACTUAL_CURRENT7_COVECTORS_THREE_WEIGHTED_FULL_SUPPORT_DERIVATIVES'),('current5_maps=maps,current7_metrics=metrics,current5_Gram=H.tolist(),fixed48_to_current5_inner_products=cross.tolist(),recovery7_from_current5=W.tolist(),recovered7_Gram=(W@H@W.T).tolist(),fixed48_to_recovered7_inner_products=(cross@W.T).tolist()','current7_maps=maps,current10_metrics=metrics,current7_Gram=H.tolist(),fixed48_to_current7_inner_products=cross.tolist(),recovery10_from_current7=W.tolist(),recovered10_Gram=(W@H@W.T).tolist(),fixed48_to_recovered10_inner_products=(cross@W.T).tolist()'),('all_current5_maps=maps','all_current7_maps=maps'),('total_direct_current_covectors=5','total_direct_current_covectors=7'),('recovered_current_parameter_derivatives=2','recovered_current_parameter_derivatives=3'),('current_original_metric_derivative_coverage=7','current_original_metric_derivative_coverage=10'),('current_failed_with_derivatives=6','current_failed_with_derivatives=9'),('unmeasured_failed_derivatives=20','unmeasured_failed_derivatives=17')]
    for a,b in swaps:cpu=change(cpu,a,b)
    oldcheck="physical=p.load('real_physical_CPU_preflight_v1.json');"
    newcheck="p.require(np.array_equal(W[7:9,:5],np.asarray(existing['recovery7_from_current5'])[5:7]) and not np.any(W[7:9,5:]),'Existing two support identities preserved in expanded coordinates');physical=p.load('real_physical_CPU_preflight_v1.json');"
    cpu=change(cpu,oldcheck,newcheck);texts[AUDIT]=cpu
    baseline=(ROOT/'assets/probe_e351_two_seam_v2.py').read_text('utf8')
    for begin,end in [('    def export_gradient(', '    def run_phase('),("                require(digest(model.state_dict())==anchor_hash",'    for label,cls in')]:common.require(gpu[gpu.index(begin):gpu.index(end,gpu.index(begin))]==baseline[baseline.index(begin):baseline.index(end,baseline.index(begin))],'Actual full-map export and original source/RNG/object restoration unchanged')
    for path,text in texts.items():write(path,text)
    source_paths=list(dict.fromkeys([x['binding']['path'] for x in old['sources']]+list(texts)+[SCALAR,SOURCE,'assets/native_guard_protection_e353_v1.py','assets/fixed_point_gate_e342_v1.py']))
    sources=[common.snapshot(x) for x in source_paths];materials=[x for x in old['materials'] if x['role'] not in ('existing_current3','E350_coverage','pilot_requirements')]
    for role,path in [('existing_current5',actual['parameter_information_manifest_binding']['path']),('current_coverage','logs/e352_seven_current_gradient_analysis_20261018/current173_derivative_coverage_v1.json'),('next_requirements',req_path),('protection_strategy','logs/e353_constraint_protection_20261018/remaining_derivative_and_finite_acceptance_strategy_v1.json'),('protection_real_replay','logs/e353_constraint_protection_20261018/actual_CPU_replay_review_v1.json'),('native_intervals','logs/e303_activity_restoration_20261014/native_interval_bank_v1.json')]:materials.append(dict(role=role,**common.snapshot(path)))
    for row in sources+materials+old['protected']:
        if row['binding']['bytes']<4<<20:common.verify(dict(binding=row['binding'],identity=row['identity']))
        else:common.require(common.identity(common.plain(ROOT/row['binding']['path']))==row['identity'],'Large unchanged input identities; full SHA deferred to owned actual runtime')
    normal=read(next(x['binding']['path'] for x in materials if x['role']=='normal_manifest'));specs=[]
    for label,key in zip(labels,metrics):
        index=normal['normal_order'].index(key);r=normal['rows'][index];specs.append(dict(label=label,metric=key,normal_index=index,scalar_value=r['scalar_value'],representation=r['representation'],normal_sha256=r['output_normal_sha256']))
    common.require(len(info['current5_maps'])==5 and req['conditional_derivative_coverage_after_two']==10 and req['conditional_failed_derivative_coverage_after_two']==9,'Correct current5 plus new2 and one new support recovery')
    OUT.mkdir();budget=save('measured_cost_and_fixed_budget_v1.json',dict(status='HISTORICAL_REFERENCE_WITH_HARD_STOP_NOT_RUNTIME_GUARANTEE',previous_two_VJP_actual_result_binding=common.snapshot(OLD+'execution_result_20261018_v1.json')['binding'],historical_GPU_parent_seconds=actual['GPU_parent_seconds'],historical_full53_by5_CPU_seconds=actual['CPU_review_seconds'],new_CPU_shape=[55,7],old_CPU_shape=[53,5],arithmetic_CPU_reference_seconds=actual['CPU_review_seconds']*(55*7)/(53*5),arithmetic_total_reference_seconds=actual['GPU_parent_seconds']+actual['CPU_review_seconds']*(55*7)/(53*5),same_two_real_backward_stages=True,proposed_shared_case_seconds=900,GPU_supervisor_seconds=660,independent_GPU_hard_stop_seconds=680,CPU_seconds=180,CPU_latest_owner_second=860,cleanup_reserve_seconds=40,field_calls_per_network=3200,new_full_map_bytes=2496675584,new_CPU_full_files=55,new_CPU_full_input_bytes=68658578560,interpretation='The small arithmetic estimate is a historical workload reference, not an upper bound or a validated new backward. Every later actual phase is hard-stopped by the fixed shared budget, with no automatic retry or extension.'))
    result=dict(old,status='PREPARED_TWO_E346_RIGHT_POSE_VJPS_CPU_ONLY',sources=sources,materials=materials,metric_specs=specs,metric_order=labels,VJP_order=labels,existing_current5_maps=info['current5_maps'],existing_current5_metrics=info['current7_metrics'][:5],measured_cost_budget_binding=budget,selection_rule='Only the two right-finger pose seam/interior scalars at unchanged E346; exactly two actual VJPs and one new full-support recovery, no additional candidates.',prospective_scope='One prospective900sec case including ordinary/checkpoint parity, two real VJPs and full55-file CPU review, then original resource cleanup. No current GPU authorization, correction solve, new point, retry, later batch or training.')
    for stale in ('existing_current3_maps','existing_current3_metrics','protection_plan_binding'):result.pop(stale,None)
    b=save('protocol_v1.json',result);print(json.dumps(dict(status=result['status'],binding=b,GPU_started=False)),flush=True)

if __name__=='__main__':main()
