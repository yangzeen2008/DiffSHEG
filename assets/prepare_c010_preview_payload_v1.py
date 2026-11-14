# -*- coding: utf-8 -*-
"""Fixed first-source x0 E1/G1 versus E1/G2, using only saved terminal outputs."""
from pathlib import Path
import ast, hashlib, json, os
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_unified_preview_20261021'
OLD='logs/c010_existing_pairing_readiness_retry1_20261021'
def bind(path):
    p=ROOT/path;h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=path,bytes=p.stat().st_size,sha256=h.hexdigest())
def check(b):assert bind(b['path'])==b,b['path']
def read(path):return json.loads((ROOT/path).read_text('utf8'))
def save(name,obj):
    with (ROOT/NS/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
def literal(name):
    return next(ast.literal_eval(n.value) for n in ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf8')).body
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))

def main():
    plan=read(OLD+'/CPU_plan_v1.json');key=read(OLD+'/private_component_provenance_and_answer_key_v1.json')
    trial=next(a for a in key['answer_key'] if (a['recipe'],a['source_index'],a['anchor_seed'])==('x0',0,144123))
    captures=[r for r in plan['captures'] if r['recipe']=='x0']
    for r in captures:check(r['binding'])
    check(plan['stats_binding'])
    with np.load(ROOT/plan['stats_binding']['path'],allow_pickle=False) as z:
        stats={k:z[k].astype(float) for k in ('aa_mean','aa_std','face_mean','face_std')}
    original={}
    for row in captures:
        with np.load(ROOT/row['binding']['path'],allow_pickle=False) as z:original[row['seed']]=z['committed'][0].astype(float)
    face=original[144123][:,141:]*stats['face_std']+stats['face_mean']
    src='data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/1/1_wayne_0_111_111.bvh'
    # Parse hierarchy only. No reference motion or facial GT is consumed or substituted.
    nodes=[];stack=[];pending=None;count=0
    with (ROOT/src).open(encoding='utf8') as f:
        for line in f:
            words=line.strip().split()
            if words==['MOTION']:break
            if not words:continue
            if words[0] in ('ROOT','JOINT') or words[:2]==['End','Site']:
                pending=len(nodes);nodes.append(dict(name=words[1] if words[0]!='End' else 'end_'+str(pending),parent=stack[-1] if stack else -1,channels=[],offset=None))
            elif words[0]=='{':stack.append(pending)
            elif words[0]=='}':stack.pop()
            elif words[0]=='OFFSET':nodes[stack[-1]]['offset']=[float(x) for x in words[1:]]
            elif words[0]=='CHANNELS':
                ns=words[2:];nodes[stack[-1]]['channels']=list(zip(ns,range(count,count+len(ns))));count+=len(ns)
    assert count==228
    channels=literal('CANONICAL_SPINE_NECK_141_CHANNELS')
    joint_nodes=[next(i for i,n in enumerate(nodes) if [c[1] for c in n['channels']]==list(channels[k:k+3])) for k in range(0,141,3)]
    assert len(set(joint_nodes))==47
    C=np.array([[1.,0,0],[0,0,-1.],[0,1.,0]])
    variants=[]
    for seed in (144123,244123):
        aa=(original[seed][:,:141]*np.maximum(stats['aa_std'],.01)+stats['aa_mean']).reshape(60,47,3)
        local=np.tile(np.eye(3),(60,len(nodes),1,1))
        local[:,joint_nodes]=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(60,47,3,3)
        global_m=np.empty_like(local)
        for i,n in enumerate(nodes):global_m[:,i]=local[:,i] if n['parent']<0 else global_m[:,n['parent']]@local[:,i]
        converted=C@global_m@C.T
        variants.append(dict(id='original' if seed==144123 else 'shuffled',gesture_seed=seed,
            source_global_rotation_quaternions_wxyz=np.roll(Rotation.from_matrix(converted.reshape(-1,3,3)).as_quat(),1,axis=1).reshape(60,len(nodes),4).tolist()))
    payload=dict(status='EXISTING_OUTPUT_RENDER_INPUT_NOT_MODEL_CANDIDATE',recipe='x0',source_index=0,clip=trial['clip'],
        selection_rule='Fixed first model/source/anchor in prior design, not selected for score or visual preference.',
        trial_id=trial['trial_id'],frames=60,fps=15,face_anchor_seed=144123,raw_face_coefficients=face.tolist(),
        variants=variants,source_nodes=nodes,canonical_source_node_indices=joint_nodes,
        body_display='All modeled rotations retained in source FK. Unmodeled rotations identity; no reference motion. Root fixed, legs static in display.',
        retarget_limits='Rocketbox has fewer spine and finger segments. Parent rotations compose into mapped global orientations; positions/shape proportions differ. Diagnostic display, not exact source kinematics.',
        display_transfer=dict(face_clip=[0,1],eyeWide_scale=.25,eyeWide_max=.20,head_rotation_scale=1,head_angle_cap=None,smoothing=False),
        original_capture_bindings=[r['binding'] for r in captures],stats_binding=plan['stats_binding'],source_BVH_binding=bind(src),
        source_bindings=[bind('assets/prepare_c010_preview_payload_v1.py'),bind(OLD+'/private_component_provenance_and_answer_key_v1.json')],
        audio=False,new_model_calls=0,new_updates=0)
    save('render_payload_v1.json',payload)
    print(json.dumps(dict(status='PREPARED_FIXED_EXISTING_PAIR',frames=60,compositions=2,source_nodes=len(nodes))))
if __name__=='__main__':main()
