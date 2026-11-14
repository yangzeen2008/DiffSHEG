# -*- coding: utf-8 -*-
"""Freeze right-finger jerk pair,12-current-map/60-file review; CPU only."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
SOURCE='assets/build_e360_right_jerk_preparation_v2.py'
NS='logs/e360_right_jerk_preparation_20261018_r2';OUT=ROOT/NS
OLD='logs/e358_left_jerk_preparation_20261018/'
BASE='logs/e356_all_pose_preparation_20261018/'
PROBE='assets/probe_e360_right_jerk_v2.py';AUDIT='assets/audit_e360_right_jerk_v2.py'
STREAM='assets/right_jerk_parameter_review_e360_v2.py';SCALAR='assets/right_jerk_scalar_e360_v2.py'
COORD='logs/run_e360_right_jerk_pipeline_20261018_v2.py';START='assets/start_e360_right_jerk_v2.py'
METRICS=['component_mse/gesture_jerk/seam/right_fingers','component_mse/gesture_jerk/interior/right_fingers']
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    with (OUT/name).open('xb') as f:f.write((json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf8'))
    return c.snapshot(NS+'/'+name)['binding']
def change(text,old,new):
    c.require(old in text,'Expected source fragment '+old[:100]);return text.replace(old,new)
def rename(text):
    for a,b in [('e356_all_pose','e360_right_jerk'),('all_pose_parameter_review_e356','right_jerk_parameter_review_e360'),('all_pose_scalar_e356','right_jerk_scalar_e360'),('TWO_E346_ALL_POSE','TWO_E346_RIGHT_JERK'),('TWO_ALL_POSE','TWO_RIGHT_JERK'),('PASS_NINE_E346_COVECTORS_AND_FOUR_SUPPORT_RECOVERIES_CPU_REVIEW','PASS_TWELVE_E346_COVECTORS_AND_FIVE_SUPPORT_RECOVERIES_CPU_REVIEW'),(BASE[:-1],NS),('all57','all60'),('full57','full60'),('57-file','60-file'),('two-all-pose','two-right-jerk'),('E356','E360')]:text=text.replace(a,b)
    text=text.replace('logs/e360_right_jerk_preparation_20261018',NS)
    for name in ['probe_e360_right_jerk', 'audit_e360_right_jerk', 'right_jerk_parameter_review_e360', 'right_jerk_scalar_e360', 'run_e360_right_jerk_pipeline_20261018', 'start_e360_right_jerk']:text=text.replace(name+'_v1',name+'_v2')
    return text

def main():
    c.framework_free();c.require(not OUT.exists(),'Unique CPU preparation')
    old=read(OLD+'protocol_v1.json');actual=read(OLD+'execution_result_20261018_v1.json');pair=read(BASE+'execution_result_20261018_v1.json');info=read(actual['parameter_information_manifest_binding']['path']);req_path='logs/e359_left_jerk_interaction_20261018/next_CPU_preparation_requirements_v1.json';req=read(req_path)
    c.require(actual['original_resources_closed'] and actual['current_direct_parameter_covectors']==10 and actual['current_metric_derivative_coverage_after']==14 and req['current_anchor_hash']==info['current_gradient_anchor_hash']==old['temporary_anchor_hash'] and req['descriptive_priority']['direct_metrics']==METRICS,'Accepted10 maps/14 rows and named right-jerk CPU scope')
    texts={};gpu=rename((ROOT/'assets/probe_e356_all_pose_v1.py').read_text('utf8'));gpu=change(gpu,"['all_pose_seam','all_pose_interior']","['right_finger_jerk_seam','right_finger_jerk_interior']");gpu=gpu.replace('two ordered E346 seam scalars','two ordered E346 right-jerk scalars').replace('two E346 seam VJPs','two E346 right-jerk VJPs');texts[PROBE]=gpu
    stream=(ROOT/'assets/all_pose_parameter_review_e356_v1.py').read_text('utf8')
    for a,b in [('==57','==60'),('range(9)','range(12)'),('np.zeros((57,9))','np.zeros((60,12))'),('np.empty((57,n)','np.empty((60,n)'),('57*coordinates*8','60*coordinates*8'),('cross.shape==(48,9) and H.shape==(9,9)','cross.shape==(48,12) and H.shape==(12,12)'),('fixed48_plus_current9','fixed48_plus_current12'),('new9_are_covectors','new12_are_covectors')]:stream=change(stream,a,b)
    stream=stream.replace('nine same-anchor','twelve same-anchor').replace('exact57-file','exact60-file').replace('Every57','Every60').replace('Fixed48/current9','Fixed48/current12');texts[STREAM]=stream
    cpu=rename((ROOT/'assets/audit_e356_all_pose_v1.py').read_text('utf8'))
    for a,b in [('existing_current7','existing_current10'),("existing['current7_maps']","existing['current10_maps']"),("existing['current7_Gram']","existing['current10_Gram']"),("existing['fixed48_to_current7_inner_products']","existing['fixed48_to_current10_inner_products']"),('len(existing)==7','len(existing)==10'),("for metric in ('component_mse/gesture_pose/full/all',):","for metric in ('component_mse/gesture_jerk/full/right_fingers',):"),('PASS_TWO_REAL_SEAM_NORMALS_AND_ONE_FULL_SUPPORT_IDENTITY_CPU','PASS_TWO_REAL_RIGHT_JERK_NORMALS_AND_ONE_FULL_SUPPORT_IDENTITY_CPU'),('expected_full_files=57','expected_full_files=60'),('71155254144','74900267520'),('FROZEN_FIXED48_CURRENT9_FULL57_FILE_REVIEW_AND_FOUR_RECOVERIES','FROZEN_FIXED48_CURRENT12_FULL60_FILE_REVIEW_AND_FIVE_RECOVERIES'),('H=products[48:57]','H=products[48:60]'),('H[:7,:7]','H[:10,:10]'),('cross[:,:7]','cross[:,:10]'),("W=np.vstack([np.eye(9),[0.,.95,0.,.05,0.,0.,0.,0.,0.],[0.,0.,.95,0.,.05,0.,0.,0.,0.],[0.,0.,0.,0.,0.,.05,.95,0.,0.],[0.,0.,0.,0.,0.,0.,0.,.05,.95]])","W=np.vstack([np.eye(12),np.pad(np.asarray(existing['recovery14_from_current10'])[10:14],((0,0),(0,2))),[0.]*10+[3/19,16/19]])"),("np.array_equal(W[9:12,:7],np.asarray(existing['recovery10_from_current7'])[7:10]) and not np.any(W[9:12,7:])","np.array_equal(W[12:16,:10],np.asarray(existing['recovery14_from_current10'])[10:14]) and not np.any(W[12:16,10:])"),('fixed48_current9_and_recovered13_information_v1.json','fixed48_current12_and_recovered17_information_v1.json'),('ACTUAL_CURRENT9_COVECTORS_FOUR_WEIGHTED_FULL_SUPPORT_DERIVATIVES','ACTUAL_CURRENT12_COVECTORS_FIVE_WEIGHTED_FULL_SUPPORT_DERIVATIVES'),('current9_maps=maps,current13_metrics=metrics,current9_Gram=H.tolist(),fixed48_to_current9_inner_products=cross.tolist(),recovery13_from_current9=W.tolist(),recovered13_Gram=(W@H@W.T).tolist(),fixed48_to_recovered13_inner_products=(cross@W.T).tolist()','current12_maps=maps,current17_metrics=metrics,current12_Gram=H.tolist(),fixed48_to_current12_inner_products=cross.tolist(),recovery17_from_current12=W.tolist(),recovered17_Gram=(W@H@W.T).tolist(),fixed48_to_recovered17_inner_products=(cross@W.T).tolist()'),('all_current9_maps=maps','all_current12_maps=maps'),('total_direct_current_covectors=9','total_direct_current_covectors=12'),('recovered_current_parameter_derivatives=4','recovered_current_parameter_derivatives=5'),('current_original_metric_derivative_coverage=13','current_original_metric_derivative_coverage=17'),('current_failed_with_derivatives=12','current_failed_with_derivatives=16'),('unmeasured_failed_derivatives=14','unmeasured_failed_derivatives=10')]:cpu=change(cpu,a,b)
    cpu=change(cpu,'support_weights=[0.05,0.95]','support_weights=[3/19,16/19]')
    old_metrics="metrics=protocol['existing_current10_metrics']+[x['metric'] for x in protocol['metric_specs']]+['component_mse/face_reconstruction/full/mouth_jaw','component_mse/gesture_pose/full/left_fingers','component_mse/gesture_pose/full/right_fingers','component_mse/gesture_pose/full/all']"
    cpu=change(cpu,old_metrics,old_metrics[:-1]+",'component_mse/gesture_jerk/full/right_fingers']")
    cpu=cpu.replace('Two actual native MSEs','Two actual native jerk MSEs').replace('Full raw48 fixed directions and actual3 current covectors','Full raw48 fixed directions and actual10 current covectors').replace('current7 anchor','current10 anchor').replace('accepted seven maps','accepted ten maps').replace('Every nine full','Every twelve full').replace('old48_and_current7','old48_and_current10').replace('Existing three support identities','Existing four support identities').replace('full reread reproduces E354 geometry','full reread reproduces E358 geometry');texts[AUDIT]=cpu
    for src,dst in [('logs/run_e356_all_pose_pipeline_20261018_v1.py',COORD),('assets/start_e356_all_pose_v1.py',START)]:
        text=rename((ROOT/src).read_text('utf8')).replace('71155254144','74900267520').replace("plan['expected_full_files']==57","plan['expected_full_files']==60");texts[dst]=text
    baseline=(ROOT/'assets/probe_e356_all_pose_v1.py').read_text('utf8')
    for begin,end in [('    def export_gradient(', '    def run_phase('),("                require(digest(model.state_dict())==anchor_hash",'    for label,cls in')]:c.require(gpu[gpu.index(begin):gpu.index(end,gpu.index(begin))]==baseline[baseline.index(begin):baseline.index(end,baseline.index(begin))],'Same actual export and original state/RNG/object restoration')
    for path,text in texts.items():
        ast.parse(text)
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    sources=[c.snapshot(path) for path in dict.fromkeys([r['binding']['path'] for r in old['sources']]+list(texts)+[SOURCE,SCALAR])]
    materials=[r for r in old['materials'] if r['role'] not in ('existing_current9','current_coverage','next_requirements')]
    for role,path in [('existing_current10',actual['parameter_information_manifest_binding']['path']),('current_coverage','logs/e359_left_jerk_interaction_20261018/current173_coverage_and_remaining10_v1.json'),('next_requirements',req_path)]:materials.append(dict(role=role,**c.snapshot(path)))
    for row in sources+materials+old['protected']:
        if row['binding']['bytes']<4<<20:c.verify(dict(binding=row['binding'],identity=row['identity']))
        else:c.require(c.identity(c.plain(ROOT/row['binding']['path']))==row['identity'],'Large input identity; actual full SHA deferred')
    normal=read(next(r['binding']['path'] for r in materials if r['role']=='normal_manifest'));labels=['right_finger_jerk_seam','right_finger_jerk_interior'];specs=[]
    for label,key in zip(labels,METRICS):
        index=normal['normal_order'].index(key);r=normal['rows'][index];specs.append(dict(label=label,metric=key,normal_index=index,scalar_value=r['scalar_value'],representation=r['representation'],normal_sha256=r['output_normal_sha256']))
    OUT.mkdir();cost=save('measured_cost_and_fixed_budget_v1.json',dict(status='MEASURED_REAL_HISTORY_FIXED15MIN_NOT_A_RUNTIME_GUARANTEE',previous_one_jerk_result_binding=c.snapshot(OLD+'execution_result_20261018_v1.json')['binding'],previous_two_VJP_result_binding=c.snapshot(BASE+'execution_result_20261018_v1.json')['binding'],historical_two_VJP_GPU_parent_seconds=pair['GPU_parent_seconds'],historical_one_jerk_GPU_parent_seconds=actual['GPU_parent_seconds'],historical_CPU_seconds=actual['CPU_review_seconds'],previous_CPU_shape=[58,10],prospective_CPU_shape=[60,12],arithmetic_CPU_reference_seconds=actual['CPU_review_seconds']*(60*12)/(58*10),proposed_shared_case_seconds=900,GPU_supervisor_seconds=660,independent_GPU_hard_stop_seconds=680,CPU_seconds=180,CPU_latest_owner_second=860,cleanup_reserve_seconds=40,field_calls_per_network=3200,new_full_map_bytes=2496675584,new_CPU_full_files=60,new_CPU_full_input_bytes=74900267520,new_VJPs=2,no_runtime_or_parameter_graph_guarantee=True))
    result=dict(old,status='PREPARED_TWO_E346_RIGHT_JERK_VJPS_CPU_ONLY',sources=sources,materials=materials,metric_specs=specs,metric_order=labels,VJP_order=labels,VJP_retain_graph=[True,False],existing_current10_maps=info['current10_maps'],existing_current10_metrics=info['current14_metrics'][:10],measured_cost_budget_binding=cost,parameter_VJPs=2,unique_parameter_metrics=2,field_cap=3200,expected_actual_field_calls=3200,expected_complete_parameter_files=2,expected_map_bytes=2496675584,expected_raw_arrays=30,physical_preflight='CPU_ORIGINAL_PHYSICAL_MODULE_ONLY_GPU_GRAPH_STILL_PENDING',selection_rule='Only right-finger jerk seam/interior at E346; two VJPs and one full-support recovery with original3/19,16/19 weights.',prospective_scope='Future separately accepted900sec case: two forwards/two real VJPs,60 full-file CPU review and cleanup. CPU preparation does not execute or authorize GPU, retry, later batch, solve, new point, update, checkpoint commit or training.')
    for key in ('existing_current9_maps','existing_current9_metrics'):result.pop(key,None)
    binding=save('protocol_v1.json',result);print(json.dumps(dict(status=result['status'],binding=binding,GPU_started=False)),flush=True)

if __name__=='__main__':main()
