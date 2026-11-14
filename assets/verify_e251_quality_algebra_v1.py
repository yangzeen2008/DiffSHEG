"""Author's second-formula audit from raw arrays; no independent-review claim."""
from pathlib import Path
import ast,hashlib,json,math,time
import numpy as np
ROOT=Path(__file__).absolute().parents[1];NS='logs/e251_self_history_quality_20261013';OUT=ROOT/NS
def bind(path):
    raw=(ROOT/path).read_bytes();return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def names(path,symbol):
    tree=ast.parse((ROOT/path).read_bytes());return list(ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==symbol for t in n.targets))))
def main():
    start=time.monotonic();p=json.loads((OUT/'protocol_v1.json').read_bytes());q=json.loads((OUT/'quality_metrics_v1.json').read_bytes());a=json.loads((OUT/'actual_outcome_v1.json').read_bytes())
    assert q['status']=='COMPLETE_DEVELOPMENT_DESCRIPTIVE_QUALITY_SCORE' and a['status']=='PASS_COMPLETE_SELF_HISTORY_GENERATION'
    joints=names('datasets/beat_bvh_layout.py','CANONICAL_SPINE_NECK_141_JOINTS');facial=names('utils/deployment_contract.py','FACIAL_CHANNELS')
    arm=[i for i,name in enumerate(joints) if name in {side+bone for side in ('R','L') for bone in ('Shoulder','Arm','Arm1','Hand')}]
    mouth=[i for i,name in enumerate(facial) if name.startswith(('mouth','jaw'))];assert len(arm)==8 and len(mouth)==27
    bankrow=next(r for r in p['materials'] if r['role']=='bank');assert bind(bankrow['binding']['path'])==bankrow['binding']
    with np.load(ROOT/bankrow['binding']['path'],allow_pickle=False) as z:
        bank={key:z[key].astype(np.float64) for key in ('aa_mean','aa_std','face_mean','face_std','raw_gt_axis_angle','raw_gt_face')}
    outputs={}
    for result in a['results']:
        b=result['committed_binding'];assert bind(b['path'])==b
        outputs[(result['steps'],result['seed'])]=np.load(ROOT/b['path'],allow_pickle=False).astype(np.float64)
    def quaternion(v):
        angle=np.sqrt(np.sum(v*v,axis=-1));factor=np.full(angle.shape,.5,dtype=np.float64)
        np.divide(np.sin(angle*.5),angle,out=factor,where=angle>0)
        return np.concatenate((v*factor[...,None],np.cos(angle*.5)[...,None]),axis=-1)
    def values(steps,seed,clip,lo,hi):
        x=outputs[(steps,seed)][clip,lo:hi];pose=(x[:,:141]*bank['aa_std']+bank['aa_mean']).reshape(hi-lo,47,3)[:,arm]
        gt=bank['raw_gt_axis_angle'][clip,lo:hi].reshape(hi-lo,47,3)[:,arm]
        dot=np.abs(np.sum(quaternion(pose)*quaternion(gt),axis=-1))
        angles=2*np.arccos(np.clip(dot,0,1))
        face=x[:,141:]*bank['face_std']+bank['face_mean'];delta=face[:,mouth]-bank['raw_gt_face'][clip,lo:hi][:,mouth]
        return angles.reshape(-1),delta.reshape(-1)
    scopes={'complete180':(0,180),'cold30':(0,30),'continuation150':(30,180)};audits=[]
    def compare(stats,angles,delta,label):
        rms=math.degrees(math.sqrt(math.fsum(float(v*v) for v in angles)/len(angles)))
        rmse=math.sqrt(math.fsum(float(v*v) for v in delta)/len(delta));matched=int(np.count_nonzero(angles<.5))
        assert abs(rms-stats['pose']['arm']['pose_rms_deg'])<1e-9
        assert matched==stats['pose']['arm']['pck_matched_count'] and len(angles)==stats['pose']['arm']['angle_sample_count']
        assert abs(rmse-stats['face']['mouth_jaw']['rmse'])<1e-12
        audits.append(dict(label=label,arm_rms_deg=rms,mouth_rmse=rmse,arm_matched=matched,arm_angle_slots=len(angles),mouth_coefficient_slots=len(delta)))
    for row in q['case_rows']:
        clip=p['clips'].index(row['clip']);lo,hi=scopes[row['scope']];angles,delta=values(row['steps'],row['seed'],clip,lo,hi)
        compare(row['statistics'],angles,delta,dict(steps=row['steps'],seed=row['seed'],clip=row['clip'],scope=row['scope']))
    for row in q['aggregate_rows']:
        lo,hi=scopes[row['scope']];pairs=[values(row['steps'],seed,clip,lo,hi) for seed in p['seeds'] for clip in range(4)]
        compare(row['statistics'],np.concatenate([r[0] for r in pairs]),np.concatenate([r[1] for r in pairs]),dict(steps=row['steps'],scope=row['scope'],aggregate=True))
    assert time.monotonic()-start<30
    report=dict(status='PASS_ALTERNATE_FORMULA_RAW_QUALITY_AUDIT',method='direct rotvec-to-quaternion dot angle plus Python math.fsum',audited_rows=audits,
        generation_actual_binding=bind(NS+'/actual_outcome_v1.json'),quality_binding=bind(NS+'/quality_metrics_v1.json'),source_binding=bind('assets/verify_e251_quality_algebra_v1.py'),
        author_is_reviewer=True,independent_review=False,model_calls=0,cuda_calls=0,optimizer_updates=0,elapsed_seconds=time.monotonic()-start,
        numerical_comparison_tolerances=dict(arm_rms_deg_absolute=1e-9,mouth_rmse_absolute=1e-12,pck_counts_exact=True),scientific_acceptance_margin_set=False)
    with (OUT/'quality_algebra_review_v1.json').open('xb') as f:f.write((json.dumps(report,sort_keys=True,separators=(',',':'))+'\n').encode('utf8'))
    print(json.dumps(dict(status=report['status'],rows=len(audits),independent_review=False,elapsed_seconds=report['elapsed_seconds'])))
if __name__=='__main__':main()
