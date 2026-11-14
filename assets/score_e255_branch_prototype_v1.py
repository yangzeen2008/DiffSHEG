"""CPU posthoc descriptive score of the real single-window branch candidate."""
from pathlib import Path
import ast,importlib.util,json,math,time
ROOT=Path(__file__).absolute().parents[1]
spec=importlib.util.spec_from_file_location('e255_runner',ROOT/'assets/probe_e255_branch_prototype_v1.py');r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
def names(path,symbol):
    tree=ast.parse((ROOT/path).read_bytes());return list(ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id==symbol for x in n.targets))))
def main():
    started=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    p=r.load('protocol_v1.json');cpu=r.load('actual_cpu_v1.json');gpu=r.load('actual_gpu_v1.json');r.check_sources(p)
    r.require(cpu['status']=='PASS_BRANCH_PROTOTYPE_CPU' and gpu['status']=='PASS_BRANCH_PROTOTYPE_GPU','Real partial CPU and full GPU replays')
    result=gpu['results'][0];r.require(result['full_all50_equivalence'] and result['bitwise_equal_grid'] and result['bitwise_original_expression_in_candidate'],'All50 replay and exact expression')
    bankrow=next(x for x in p['materials'] if x['role']=='bank');r.verify(dict(binding=bankrow['binding'],identity=bankrow['identity']))
    with np.load(ROOT/bankrow['binding']['path'],allow_pickle=False) as z:bank={k:z[k].astype(np.float64) for k in ('aa_mean','aa_std','face_mean','face_std','raw_gt_axis_angle','raw_gt_face')}
    joints=names('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS');facial=names('utils/deployment_contract.py','FACIAL_CHANNELS')
    arms=[i for i,n in enumerate(joints) if n in {s+b for s in ('R','L') for b in ('Shoulder','Arm','Arm1','Hand')}];mouth=[i for i,n in enumerate(facial) if n.startswith(('mouth','jaw'))]
    arrays={}
    for label,b in result['bindings'].items():
        r.require(r.snapshot(b['path'])['binding']==b,'Actual original output');arrays[label]=np.load(ROOT/b['path'],allow_pickle=False).astype(np.float64)
    r.require(np.array_equal(arrays['reference'],arrays['equal']) and np.array_equal(arrays['reference'][...,141:],arrays['candidate'][...,141:]),'Raw full equal-grid and face equality')
    rows=[]
    def angle(x,y):return ((Rotation.from_rotvec(x.reshape(-1,3)).inv()*Rotation.from_rotvec(y.reshape(-1,3))).magnitude()*180/math.pi).reshape(x.shape[:-1])
    for label in ('reference','candidate'):
        x=arrays[label][:,20:30];pose=(x[...,:141]*bank['aa_std']+bank['aa_mean']).reshape(4,10,47,3);face=x[...,141:]*bank['face_std']+bank['face_mean'];pe=angle(bank['raw_gt_axis_angle'][:,90:100].reshape(4,10,47,3),pose)**2;fe=(face-bank['raw_gt_face'][:,90:100])**2
        for ci,clip in enumerate(p['clips']):rows.append(dict(clip=clip,method=label,arm_RMS_deg=math.sqrt(math.fsum(float(pe[ci,t,k]) for t in range(10) for k in arms)/80),mouth_RMSE=math.sqrt(math.fsum(float(fe[ci,t,k]) for t in range(10) for k in mouth)/270),frames=[90,100],arm_slots=80,mouth_slots=270))
    old=json.loads((ROOT/'logs/e252_solomon_drift_20261013/drift_metrics_v1.json').read_bytes())
    for row in rows:
        if row['method']=='reference':
            ref=next(x for x in old['commit_block_rows'] if x['clip']==row['clip'] and x['seed']==144123 and x['window_index']==7)
            r.require(abs(row['mouth_RMSE']-ref['mouth_RMSE50'])<1e-12 and abs(row['arm_RMS_deg']-ref['arm_RMSE50'])<1e-9,'Original single block scoring')
    spec=importlib.util.spec_from_file_location('e252_cpu',ROOT/'assets/analyze_e252_solomon_drift_v1.py');memory=importlib.util.module_from_spec(spec);spec.loader.exec_module(memory)
    r.require(time.monotonic()-started<p['CPU_score_seconds'] and memory.rss()<p['CPU_score_rss_bytes'],'Observed CPU score budget')
    report=dict(status='COMPLETE_SINGLE_WINDOW_BRANCH_PROTOTYPE_SCORE',case_rows=rows,original_expression_bitwise_preserved=True,GT_only_posthoc_CPU=True,history_source='saved full50 joint history; candidate own-history chain not run',quality='EVALUATED_OPEN_DEVELOPMENT_ONLY',formal_margin='NOT_SET',full_chain_quality_evaluated=False,standalone_candidate_wall_cost_measured=False,no_speedup_claim=True,
        gpu_actual_binding=r.snapshot(r.NS+'/actual_gpu_v1.json')['binding'],cpu_actual_binding=r.snapshot(r.NS+'/actual_cpu_v1.json')['binding'],source_snapshot=r.snapshot('assets/score_e255_branch_prototype_v1.py'),
        elapsed_seconds=time.monotonic()-started,peak_rss_bytes=memory.rss(),OS_hard_timeout=False,author_is_reviewer=True,independent_review=False,model_calls=0,cuda_calls=0,optimizer_updates=0,training_admission='NO_GO')
    print(json.dumps(dict(status=report['status'],binding=r.save('prototype_quality_v1.json',report),rows=rows)))
if __name__=='__main__':main()
