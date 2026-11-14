# -*- coding: utf-8 -*-
"""Integrate frozen 48 trials; one owned CPU geometry worker, no rendering."""
from pathlib import Path
import ast, hashlib, json, os, subprocess, time
import numpy as np
import psutil
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_all_pair_layout_audit_retry1_20261021'; OUT=ROOT/NS
OLD='logs/c010_existing_pairing_readiness_retry1_20261021'
PRE='logs/c010_unified_preview_20261021'
FACE='logs/c010_dynamic_face_visibility_retry1_20261021'
SELF='assets/run_c010_all_pair_layout_audit_v2.py'
WORKER='assets/audit_c010_all_pair_geometry_v2.py'
BLENDER=Path('F:/steam/steamapps/common/Blender/blender.exe')

def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    path=Path(p);path=path if path.is_absolute() else ROOT/path
    h=hashlib.sha256()
    with path.open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())
def check(b):assert bind(b['path'])==b,b['path']
def save(name,data):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
def hierarchy(path):
    nodes=[];stack=[];pending=None;count=0
    with (ROOT/path).open(encoding='utf8') as f:
        for line in f:
            w=line.strip().split()
            if w==['MOTION']:break
            if not w:continue
            if w[0] in ('ROOT','JOINT') or w[:2]==['End','Site']:
                pending=len(nodes);nodes.append(dict(name=w[1] if w[0]!='End' else 'end_'+str(pending),parent=stack[-1] if stack else -1,channels=[],offset=None))
            elif w[0]=='{':stack.append(pending)
            elif w[0]=='}':stack.pop()
            elif w[0]=='OFFSET':nodes[stack[-1]]['offset']=[float(x) for x in w[1:]]
            elif w[0]=='CHANNELS':
                nodes[stack[-1]]['channels']=list(zip(w[2:],range(count,count+len(w[2:]))));count+=len(w[2:])
    assert count==228 and not stack
    return nodes

def main():
    assert not OUT.exists(),'Exclusive new namespace'
    assert psutil.virtual_memory().available>6<<30
    assert not any((p.info['name'] or '').lower()=='blender.exe' for p in psutil.process_iter(['name']))
    public=read(OLD+'/trial_metadata_v1.json');private=read(OLD+'/private_component_provenance_and_answer_key_v1.json');old=read(OLD+'/CPU_plan_v1.json')
    assert len(public['trials'])==48 and len(private['answer_key'])==48
    sources=[];inputs=[bind(p) for p in (SELF,WORKER,'assets/render_c010_unified_preview_v1.py',
        'datasets/beat_bvh_layout.py',OLD+'/trial_metadata_v1.json',OLD+'/private_component_provenance_and_answer_key_v1.json',
        OLD+'/CPU_plan_v1.json',PRE+'/paired_animation_v1.blend',PRE+'/render_payload_v1.json',
        FACE+'/fixed_camera_plan_v1.json','assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json',str(BLENDER))]
    inputs+=[r['binding'] for r in old['captures']]+[old['stats_binding']]
    for b in inputs:check(b)
    channels=next(ast.literal_eval(n.value) for n in ast.parse((ROOT/'datasets/beat_bvh_layout.py').read_text('utf8')).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CANONICAL_SPINE_NECK_141_CHANNELS' for t in n.targets))
    for i,row in enumerate(old['audio_inventory']):
        path=row['assets']['motion_path']['path'];nodes=hierarchy(path);inputs.append(bind(path))
        joints=[next(j for j,n in enumerate(nodes) if [c[1] for c in n['channels']]==list(channels[k:k+3])) for k in range(0,141,3)]
        sources.append(dict(source_index=i,clip=row['clip'],nodes=nodes,joint_nodes=joints))
    with np.load(ROOT/old['stats_binding']['path'],allow_pickle=False) as z:stats={k:z[k].astype(float) for k in ('aa_mean','aa_std','face_mean','face_std')}
    data={};rows={}
    for row in old['captures']:
        assert row['step']==240
        with np.load(ROOT/row['binding']['path'],allow_pickle=False) as z:
            a=z['committed'].astype(float);assert a.shape==(8,60,192) and np.isfinite(a).all()
            data[row['binding']['path']]=a;rows[row['binding']['path']]=row
    gestures=[];faces=[];quats=[];rawfaces=[];lookup={}
    C=np.array([[1.,0,0],[0,0,-1.],[0,1.,0]])
    for key,c in sorted(private['components'].items()):
        row=rows[c['capture_binding']['path']];s=c['source_index'];a=data[c['capture_binding']['path']][s]
        assert c['stats_binding']==old['stats_binding'] and c['frame_slice']==[0,60]
        entry=dict(component=key,recipe=row['recipe'],seed=row['seed'],source_index=s)
        if key.startswith('e_'):
            assert c['channel_slice']==[141,192]
            lookup[key]=len(faces);faces.append(entry);rawfaces.append(a[:,141:]*stats['face_std']+stats['face_mean'])
        else:
            assert c['channel_slice']==[0,141]
            source=sources[s];nodes=source['nodes'];aa=(a[:,:141]*np.maximum(stats['aa_std'],.01)+stats['aa_mean']).reshape(60,47,3)
            local=np.tile(np.eye(3),(60,len(nodes),1,1));local[:,source['joint_nodes']]=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(60,47,3,3)
            global_m=np.empty_like(local)
            for j,n in enumerate(nodes):global_m[:,j]=local[:,j] if n['parent']<0 else global_m[:,n['parent']]@local[:,j]
            q=np.roll(Rotation.from_matrix((C@global_m@C.T).reshape(-1,3,3)).as_quat(),1,axis=1).reshape(60,len(nodes),4)
            lookup[key]=len(gestures);gestures.append(entry);quats.append(q)
    assert len(faces)==len(gestures)==48
    answers={r['trial_id']:r for r in private['answer_key']};compositions=[];assignments=[];counts={}
    for trial in public['trials']:
        answer=answers[trial['trial_id']];assert trial['frames']==60 and trial['fps']==15
        assert len({a['expression_component'] for a in trial['alternatives'].values()})==1
        for side,a in trial['alternatives'].items():
            e=lookup[a['expression_component']];g=lookup[a['gesture_component']];er=faces[e];gr=gestures[g]
            assert er['recipe']==gr['recipe']==answer['recipe'] and er['source_index']==gr['source_index']==answer['source_index']
            assert er['seed']==answer['anchor_seed']
            matched=er['seed']==gr['seed'];assert matched==(side==answer['matched_side'])
            pair=(e,g);assert pair not in counts,'Each full composition occurs once in original 48 trials'
            counts[pair]=1;index=len(compositions);compositions.append(dict(expression_index=e,gesture_index=g,source_index=er['source_index']))
            assignments.append(dict(trial_id=trial['trial_id'],side=side,composition_index=index,expression_component=a['expression_component'],gesture_component=a['gesture_component']))
    assert len(compositions)==96
    assert sum(a['matched_side']=='left' for a in answers.values())==24
    for r in ('x0','velocity','zero'):assert sum(a['recipe']==r and a['matched_side']=='left' for a in answers.values())==8
    for g in range(48):assert sum(c['gesture_index']==g for c in compositions)==2
    for e in range(48):assert sum(c['expression_index']==e for c in compositions)==2
    OUT.mkdir()
    with (OUT/'geometry_inputs_v1.npz').open('xb') as f:np.savez(f,quaternions=np.asarray(quats),raw_faces=np.asarray(rawfaces))
    inputs.append(bind(NS+'/geometry_inputs_v1.npz'))
    plan=dict(status='CPU_ONLY_48_TRIAL_LAYOUT_INTEGRATION',input_bindings=inputs,sources=sources,faces=faces,gestures=gestures,
        compositions=compositions,assignments=assignments,original_trial_order_preserved=True,matched_side_counts=dict(left=24,right=24),
        full_body_face_anchor_required=True,gesture_only_body_reuse_invalid=True,frames_per_composition=60,
        resolution_candidates=[480,640,720,960],minimum_head_region_pixels=180,margin_factor=1.40,
        reference_vertex_tolerance_metres=.00005,CPU_seconds=600,RSS_limit_bytes=3<<30,
        scene_binding=bind(PRE+'/paired_animation_v1.blend'),no_render=True,no_models=True,no_updates=True,
        reference_payload=PRE+'/render_payload_v1.json',numerical_geometry_check_is_not_perceptibility_or_quality=True)
    save('integration_plan_v1.json',plan)
    start=time.monotonic();peak=0;reason=None
    command=[str(BLENDER),'--background','--factory-startup','--disable-autoexec',str(ROOT/plan['scene_binding']['path']),'--python-exit-code','1','--python',str(ROOT/WORKER)]
    with (OUT/'CPU_geometry_stdout_v1.txt').open('xb') as log:
        child=subprocess.Popen(command,cwd=str(ROOT),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4'),stdout=log,stderr=subprocess.STDOUT)
        p=psutil.Process(child.pid);birth=p.create_time()
        try:
            while child.poll() is None:
                try:peak=max(peak,p.memory_info().rss)
                except psutil.NoSuchProcess:pass
                if time.monotonic()-start>600:reason='600-second deadline'
                if peak>3<<30:reason='3GiB RSS cap'
                if (OUT/'STOP.json').exists():reason='STOP'
                if reason:child.kill();break
                time.sleep(.5)
            code=child.wait(timeout=15)
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    for b in inputs:check(b)
    save('CPU_process_exit_v1.json',dict(returncode=code,stop_reason=reason,pid=child.pid,birth=birth,elapsed_seconds=time.monotonic()-start,
        peak_RSS_bytes=peak,process_exited_and_reaped=True,inputs_unchanged=True,render_calls=0,new_model_calls=0,new_updates=0))
    print(json.dumps(dict(returncode=code,elapsed_seconds=time.monotonic()-start,peak_RSS_bytes=peak)))
    assert code==0 and reason is None,'See owned geometry stdout'
if __name__=='__main__':main()
