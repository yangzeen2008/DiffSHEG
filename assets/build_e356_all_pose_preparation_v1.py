# -*- coding: utf-8 -*-
"""Freeze two all-pose VJPs and full57-file CPU review without running CUDA."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
NS='logs/e356_all_pose_preparation_20261018';OUT=ROOT/NS
SOURCE='assets/build_e356_all_pose_preparation_v1.py'
PROBE='assets/probe_e356_all_pose_v1.py';AUDIT='assets/audit_e356_all_pose_v1.py'
STREAM='assets/all_pose_parameter_review_e356_v1.py';SCALAR='assets/all_pose_scalar_e356_v1.py'
COORD='logs/run_e356_all_pose_pipeline_20261018_v1.py';START='assets/start_e356_all_pose_v1.py'
OLD='logs/e354_right_pose_preparation_20261018/'
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    raw=(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8')
    with (OUT/name).open('xb') as f:f.write(raw)
    return c.snapshot(NS+'/'+name)['binding']
def change(text,old,new):
    c.require(old in text,'Expected measured source fragment '+old[:90]);return text.replace(old,new)
def rename(text):
    for a,b in [('probe_e354_right_pose_v1','probe_e356_all_pose_v1'),('audit_e354_right_pose_v1','audit_e356_all_pose_v1'),('run_e354_right_pose_pipeline_20261018_v1','run_e356_all_pose_pipeline_20261018_v1'),('start_e354_right_pose_v1','start_e356_all_pose_v1'),('right_pose_parameter_review_e354_v1','all_pose_parameter_review_e356_v1'),('right_pose_scalar_e354_v1','all_pose_scalar_e356_v1'),('TWO_E346_RIGHT_POSE','TWO_E346_ALL_POSE'),('TWO_RIGHT_POSE','TWO_ALL_POSE'),('PASS_SEVEN_E346_COVECTORS_AND_THREE_SUPPORT_RECOVERIES_CPU_REVIEW','PASS_NINE_E346_COVECTORS_AND_FOUR_SUPPORT_RECOVERIES_CPU_REVIEW'),(OLD[:-1],NS),('all55','all57'),('full55','full57'),('CPU55-file','CPU57-file'),('complete55-file','complete57-file'),('two-right-pose','two-all-pose'),('E354','E356')]:text=text.replace(a,b)
    return text
def main():
    c.framework_free();c.require(not OUT.exists(),'New all-pose CPU preparation')
    old=read(OLD+'protocol_v1.json');actual=read(OLD+'execution_result_20261018_v1.json');info=read(actual['parameter_information_manifest_binding']['path']);req_path='logs/e355_right_pose_amplitude_20261018/next_all_pose_CPU_preparation_requirements_v1.json';req=read(req_path)
    c.require(actual['original_resources_closed'] and actual['current_direct_parameter_covectors']==7 and actual['current_metric_derivative_coverage_after']==10 and req['current_anchor_hash']==info['current_gradient_anchor_hash']==old['temporary_anchor_hash'],'Accepted seven direct maps, ten rows and unchanged E346 anchor')
    texts={};gpu=rename((ROOT/'assets/probe_e354_right_pose_v1.py').read_text('utf8'))
    gpu=change(gpu,"['right_finger_pose_seam', 'right_finger_pose_interior']","['all_pose_seam','all_pose_interior']");texts[PROBE]=gpu
    stream=(ROOT/'assets/right_pose_parameter_review_e354_v1.py').read_text('utf8')
    for a,b in [('len(inputs)==55','len(inputs)==57'),("len({x['binding']['path'] for x in inputs})==55","len({x['binding']['path'] for x in inputs})==57"),('range(7)','range(9)'),('np.zeros((55,7))','np.zeros((57,9))'),('np.empty((55,n)','np.empty((57,n)'),('55*coordinates*8','57*coordinates*8'),('cross.shape==(48,7) and H.shape==(7,7)','cross.shape==(48,9) and H.shape==(9,9)'),('fixed48_plus_current7','fixed48_plus_current9'),('new7_are_covectors','new9_are_covectors'),('seven same-anchor','nine same-anchor'),('current7 coordinate','current9 coordinate'),('exact55-file','exact57-file'),('Every55','Every57')]:stream=change(stream,a,b)
    body=next(n for n in ast.parse(stream).body if isinstance(n,ast.FunctionDef) and n.name=='stream');numbers=[n.value for n in ast.walk(body) if isinstance(n,ast.Constant) and type(n.value) is int]
    c.require(55 not in numbers and "len(inputs)==57 and len({x['binding']['path'] for x in inputs})==57" in stream and 'np.zeros((57,9))' in stream and 'range(9)' in stream,'All57 input uniqueness, nine-column products/digests and stream size checked before freezing');texts[STREAM]=stream
    for src,dst in [('logs/run_e354_right_pose_pipeline_20261018_v1.py',COORD),('assets/start_e354_right_pose_v1.py',START)]:
        text=rename((ROOT/src).read_text('utf8'));text=change(text,'68658578560','71155254144') if '68658578560' in text else text;text=text.replace("plan['expected_full_files']==55","plan['expected_full_files']==57");texts[dst]=text
    cpu=rename((ROOT/'assets/audit_e354_right_pose_v1.py').read_text('utf8'))
    swaps=[('existing_current5','existing_current7'),("existing['current5_maps']","existing['current7_maps']"),("existing['current5_Gram']","existing['current7_Gram']"),("existing['fixed48_to_current5_inner_products']","existing['fixed48_to_current7_inner_products']"),('len(existing)==5','len(existing)==7'),('component_mse/gesture_pose/full/right_fingers','component_mse/gesture_pose/full/all'),('expected_full_files=55','expected_full_files=57'),('expected_full_stream_bytes=68658578560','expected_full_stream_bytes=71155254144'),('FROZEN_FIXED48_CURRENT7_FULL55_FILE_REVIEW_AND_THREE_RECOVERIES','FROZEN_FIXED48_CURRENT9_FULL57_FILE_REVIEW_AND_FOUR_RECOVERIES'),('H=products[48:55]','H=products[48:57]'),('H[:5,:5]','H[:7,:7]'),('cross[:,:5]','cross[:,:7]'),('full reread reproduces E351 geometry','full reread reproduces E354 geometry'),("W=np.vstack([np.eye(7),[0.,.95,0.,.05,0.,0.,0.],[0.,0.,.95,0.,.05,0.,0.],[0.,0.,0.,0.,0.,.05,.95]])","W=np.vstack([np.eye(9),[0.,.95,0.,.05,0.,0.,0.,0.,0.],[0.,0.,.95,0.,.05,0.,0.,0.,0.],[0.,0.,0.,0.,0.,.05,.95,0.,0.],[0.,0.,0.,0.,0.,0.,0.,.05,.95]])"),('fixed48_current7_and_recovered10_information_v1.json','fixed48_current9_and_recovered13_information_v1.json'),('ACTUAL_CURRENT7_COVECTORS_THREE_WEIGHTED_FULL_SUPPORT_DERIVATIVES','ACTUAL_CURRENT9_COVECTORS_FOUR_WEIGHTED_FULL_SUPPORT_DERIVATIVES'),('current7_maps=maps,current10_metrics=metrics,current7_Gram=H.tolist(),fixed48_to_current7_inner_products=cross.tolist(),recovery10_from_current7=W.tolist(),recovered10_Gram=(W@H@W.T).tolist(),fixed48_to_recovered10_inner_products=(cross@W.T).tolist()','current9_maps=maps,current13_metrics=metrics,current9_Gram=H.tolist(),fixed48_to_current9_inner_products=cross.tolist(),recovery13_from_current9=W.tolist(),recovered13_Gram=(W@H@W.T).tolist(),fixed48_to_recovered13_inner_products=(cross@W.T).tolist()'),('all_current7_maps=maps','all_current9_maps=maps'),('total_direct_current_covectors=7','total_direct_current_covectors=9'),('recovered_current_parameter_derivatives=3','recovered_current_parameter_derivatives=4'),('current_original_metric_derivative_coverage=10','current_original_metric_derivative_coverage=13'),('current_failed_with_derivatives=9','current_failed_with_derivatives=12'),('unmeasured_failed_derivatives=17','unmeasured_failed_derivatives=14'),("np.array_equal(W[7:9,:5],np.asarray(existing['recovery7_from_current5'])[5:7]) and not np.any(W[7:9,5:])","np.array_equal(W[9:12,:7],np.asarray(existing['recovery10_from_current7'])[7:10]) and not np.any(W[9:12,7:])"),('Existing two support identities','Existing three support identities'),('old48_and_current3_file_identities_checked','old48_and_current7_file_identities_checked'),('current3 anchor','current7 anchor'),('Already accepted three maps','Already accepted seven maps'),('Every five full named-coordinate','Every nine full named-coordinate')]
    for a,b in swaps:cpu=change(cpu,a,b)
    # The blanket preflight full/all replacement above also touched the prior
    # recovered-right row. Restore that row and append the one new all-pose row.
    old_metrics="metrics=protocol['existing_current7_metrics']+[x['metric'] for x in protocol['metric_specs']]+['component_mse/face_reconstruction/full/mouth_jaw','component_mse/gesture_pose/full/left_fingers','component_mse/gesture_pose/full/all']"
    new_metrics="metrics=protocol['existing_current7_metrics']+[x['metric'] for x in protocol['metric_specs']]+['component_mse/face_reconstruction/full/mouth_jaw','component_mse/gesture_pose/full/left_fingers','component_mse/gesture_pose/full/right_fingers','component_mse/gesture_pose/full/all']"
    cpu=change(cpu,old_metrics,new_metrics);texts[AUDIT]=cpu
    baseline=(ROOT/'assets/probe_e354_right_pose_v1.py').read_text('utf8')
    for begin,end in [('    def export_gradient(', '    def run_phase('),("                require(digest(model.state_dict())==anchor_hash",'    for label,cls in')]:c.require(gpu[gpu.index(begin):gpu.index(end,gpu.index(begin))]==baseline[baseline.index(begin):baseline.index(end,baseline.index(begin))],'Real parameter map export and original source/RNG/object restoration unchanged')
    for path,text in texts.items():
        ast.parse(text)
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    source_paths=list(dict.fromkeys([r['binding']['path'] for r in old['sources']]+list(texts)+[SOURCE,SCALAR]));sources=[c.snapshot(path) for path in source_paths]
    materials=[r for r in old['materials'] if r['role'] not in ('existing_current5','current_coverage','next_requirements')]
    for role,path in [('existing_current7',actual['parameter_information_manifest_binding']['path']),('current_coverage','logs/e355_right_pose_amplitude_20261018/current173_coverage_and_remaining13_v1.json'),('next_requirements',req_path)]:materials.append(dict(role=role,**c.snapshot(path)))
    for row in sources+materials+old['protected']:
        if row['binding']['bytes']<4<<20:c.verify(dict(binding=row['binding'],identity=row['identity']))
        else:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Immutable large source identity; actual-case complete hashes pending')
    normal=read(next(r['binding']['path'] for r in materials if r['role']=='normal_manifest'));labels=['all_pose_seam','all_pose_interior'];specs=[]
    for label,key in zip(labels,req['metrics']):
        index=normal['normal_order'].index(key);r=normal['rows'][index];specs.append(dict(label=label,metric=key,normal_index=index,scalar_value=r['scalar_value'],representation=r['representation'],normal_sha256=r['output_normal_sha256']))
    c.require(req['conditional_coverage_after_two']==13 and len(info['current7_maps'])==7,'Only the two agreed all-pose scalars and seven existing full maps')
    OUT.mkdir();cost=save('measured_cost_and_fixed_budget_v1.json',dict(status='MEASURED_HISTORY_AND_FIXED_HARD_STOP_NOT_RUNTIME_GUARANTEE',previous_two_VJP_result_binding=c.snapshot(OLD+'execution_result_20261018_v1.json')['binding'],historical_GPU_parent_seconds=actual['GPU_parent_seconds'],historical_full55_by7_CPU_seconds=actual['CPU_review_seconds'],old_CPU_shape=[55,7],new_CPU_shape=[57,9],arithmetic_CPU_reference_seconds=actual['CPU_review_seconds']*(57*9)/(55*7),arithmetic_total_reference_seconds=actual['GPU_parent_seconds']+actual['CPU_review_seconds']*(57*9)/(55*7),proposed_shared_case_seconds=900,GPU_supervisor_seconds=660,independent_GPU_hard_stop_seconds=680,CPU_seconds=180,CPU_latest_owner_second=860,cleanup_reserve_seconds=40,field_calls_per_network=3200,new_full_map_bytes=2496675584,new_CPU_full_files=57,new_CPU_full_input_bytes=71155254144,interpretation='Reference arithmetic from the preceding real two-VJP case is not a guarantee or parameter-graph validation. The one future case is stopped within the unchanged shared900sec; no automatic extension or retry.'))
    result=dict(old,status='PREPARED_TWO_E346_ALL_POSE_VJPS_CPU_ONLY',sources=sources,materials=materials,metric_specs=specs,metric_order=labels,VJP_order=labels,existing_current7_maps=info['current7_maps'],existing_current7_metrics=info['current10_metrics'][:7],measured_cost_budget_binding=cost,selection_rule='Exactly all-pose seam/interior at unchanged E346, two real VJPs and one new weighted full-support recovery; no other batch or corrected point.',prospective_scope='A future separately bound900sec case contains two forwards, two real parameter VJPs, full57-file CPU review and cleanup. This preparation never starts GPU or authorizes a correction solve, new point, update, retry or training.')
    for stale in ('existing_current5_maps','existing_current5_metrics'):result.pop(stale,None)
    b=save('protocol_v1.json',result);print(json.dumps(dict(status=result['status'],binding=b,GPU_started=False)),flush=True)

if __name__=='__main__':main()
