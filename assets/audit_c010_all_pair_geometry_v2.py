# -*- coding: utf-8 -*-
"""Actual skin evaluation of 96 frozen compositions; never invoke render."""
from pathlib import Path
import bpy
from mathutils import Matrix, Quaternion, Vector
import json, math, runpy, time
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/c010_all_pair_layout_audit_retry1_20261021';START=time.monotonic()
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def save(name,data):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
def budget():assert time.monotonic()-START<590 and not (OUT/'STOP.json').exists(),'CPU590s/STOP'
def coordinates(mesh):
    obj=mesh.evaluated_get(bpy.context.evaluated_depsgraph_get());co=np.empty((len(obj.data.vertices),3),np.float32);obj.data.vertices.foreach_get('co',co.ravel());m=np.asarray(obj.matrix_world,float)
    return co.astype(float)@m[:3,:3].T+m[:3,3]
def main():
    assert bpy.app.background and bpy.app.version>=(5,2,0)
    plan=read('logs/c010_all_pair_layout_audit_retry1_20261021/integration_plan_v1.json')
    util=runpy.run_path(str(ROOT/'assets/render_c010_unified_preview_v1.py'));mapping=util['bone_map']();oriented=util['oriented_frame']
    scene=bpy.context.scene;rig=bpy.data.objects['C010_original_rig'];mesh=bpy.data.objects['C010_original_avatar']
    print(rig.data.bones[0].convert_local_to_pose.__doc__,flush=True)
    ref=[];refposes=[];shift=np.array([-.85,0,0])
    observed=('Bip01 Head','Bip01 L Hand','Bip01 R Hand')
    for frame in range(60):
        budget();scene.frame_set(frame+1);bpy.context.view_layer.update();ref.append(coordinates(mesh)-shift)
        refposes.append(np.array([list((rig.matrix_world@rig.pose.bones[n].matrix).translation) for n in observed])-shift)
    rig.animation_data_clear();mesh.animation_data_clear();mesh.data.shape_keys.animation_data_clear()
    rw=rig.matrix_world.copy();mw=mesh.matrix_world.copy();rw.translation-=Vector(shift);mw.translation-=Vector(shift);rig.matrix_world=rw;mesh.matrix_world=mw
    bpy.context.view_layer.update()
    inv=rig.matrix_world.inverted();rest={b.name:rig.matrix_world@b.matrix_local for b in rig.data.bones};order=sorted(rig.pose.bones,key=lambda b:len(b.parent_recursive))
    for b in order:b.rotation_mode='QUATERNION';b.matrix_basis=Matrix.Identity(4)
    names=read('assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json')['channels'];keys=mesh.data.shape_keys.key_blocks
    targets=[next(k for k in keys if k.name==c['target'] or k.name.endswith('.'+c['target'])) for c in names]
    for k in keys:k.value=0
    head=rig.data.bones['Bip01 Head'];hb={head.name}|{b.name for b in head.children_recursive};groups={g.index for g in mesh.vertex_groups if g.name in hb}
    roi=np.array([sum(g.weight for g in v.groups if g.group in groups) for v in mesh.data.vertices])>=.5;assert roi.sum()==2299
    calibrations=[];C=Matrix(((1,0,0),(0,0,-1),(0,1,0)))
    for source in plan['sources']:
        nodes=source['nodes'];index={n['name']:i for i,n in enumerate(nodes)};align={}
        for target,src in mapping.items():
            b=rig.data.bones[target]
            if target=='Bip01 Head':align[target]=Matrix.Identity(3);continue
            children=[c for c in b.children if c.name in mapping]
            if target.endswith('Hand'):children=[rig.data.bones[target.replace('Hand','Finger2')]]
            direction=(rig.matrix_world@(children[0].head_local if children else b.head_local))-(rig.matrix_world@(b.head_local if children else b.parent.head_local))
            sc=[n for n in nodes if n['parent']==index[src]];assert sc
            sd=C@Vector(sc[0]['offset'])
            if sd.length<1e-5:sd=C@Vector(nodes[index[src]]['offset'])
            align[target]=oriented(sd,Vector((0,-1,0)))@oriented(direction,Vector((0,-1,0))).transposed()
        calibrations.append((index,align))
    with np.load(OUT/'geometry_inputs_v1.npz',allow_pickle=False) as z:qs=z['quaternions'];faces=z['raw_faces']
    def set_pose(q,s):
        index,align=calibrations[s];poses={}
        for b in order:
            if b.name in mapping:
                rot=Quaternion(q[index[mapping[b.name]]]).to_matrix()@align[b.name]@rest[b.name].to_quaternion().to_matrix()
                pos=rest[b.name].translation.copy() if b.parent is None else (rig.matrix_world@poses[b.parent.name])@(rest[b.parent.name].inverted()@rest[b.name].translation)
                world=rot.to_4x4()@Matrix.Diagonal((.01,.01,.01,1));world.translation=pos;desired=inv@world
            elif b.parent is None or any(w in b.name for w in ('Thigh','Calf','Foot','Toe')):desired=inv@rest[b.name]
            else:desired=None
            kwargs={} if b.parent is None else dict(parent_matrix=poses[b.parent.name],parent_matrix_local=b.parent.bone.matrix_local)
            b.matrix_basis=Matrix.Identity(4) if desired is None else b.bone.convert_local_to_pose(desired,b.bone.matrix_local,invert=True,**kwargs)
            poses[b.name]=b.bone.convert_local_to_pose(b.matrix_basis,b.bone.matrix_local,**kwargs)
    def set_face(raw):
        applied=np.clip(raw,0,1)
        for j in (20,21):applied[j]=min(max(raw[j],0)*.25,.20)
        for k,v in zip(targets,applied):k.value=float(v)
    gi=next(i for i,g in enumerate(plan['gestures']) if (g['recipe'],g['source_index'],g['seed'])==('x0',0,144123));ei=next(i for i,e in enumerate(plan['faces']) if (e['recipe'],e['source_index'],e['seed'])==('x0',0,144123))
    maxvertex=0;maxpose=0
    for frame in range(60):
        budget();set_pose(qs[gi,frame],0);set_face(faces[ei,frame]);bpy.context.view_layer.update()
        maxvertex=max(maxvertex,float(np.max(np.linalg.norm(coordinates(mesh)-ref[frame],axis=1))))
        points=np.array([list((rig.matrix_world@rig.pose.bones[n].matrix).translation) for n in observed]);maxpose=max(maxpose,float(np.max(np.linalg.norm(points-refposes[frame],axis=1))))
    save('reference_parity_v1.json',dict(frames=60,vertices_per_frame=len(mesh.data.vertices),max_vertex_error_metres=maxvertex,max_head_hand_error_metres=maxpose,tolerance_metres=plan['reference_vertex_tolerance_metres'],actual_saved_scene_reference=True,passed=maxvertex<plan['reference_vertex_tolerance_metres'] and maxpose<plan['reference_vertex_tolerance_metres']))
    assert maxvertex<plan['reference_vertex_tolerance_metres'] and maxpose<plan['reference_vertex_tolerance_metres'],(maxvertex,maxpose)
    bounds=[];height_min=math.inf;body_low=np.full(3,np.inf);body_high=-body_low;face_low=body_low.copy();face_high=body_high.copy()
    old=read('logs/c010_dynamic_face_visibility_retry1_20261021/fixed_camera_plan_v1.json');old_center=np.array(old['camera_location'])[[0,2]];half=old['orthographic_scale']/2;old_out=0
    for ci,c in enumerate(plan['compositions']):
        bl=np.full(3,np.inf);bh=-bl;fl=bl.copy();fh=bh.copy();mh=math.inf
        for frame in range(60):
            budget();set_pose(qs[c['gesture_index'],frame],c['source_index']);set_face(faces[c['expression_index'],frame]);bpy.context.view_layer.update();points=coordinates(mesh);assert np.isfinite(points).all();headpoints=points[roi]
            low=points.min(axis=0);high=points.max(axis=0);hl=headpoints.min(axis=0);hh=headpoints.max(axis=0)
            bl=np.minimum(bl,low);bh=np.maximum(bh,high);fl=np.minimum(fl,hl);fh=np.maximum(fh,hh);mh=min(mh,float(hh[2]-hl[2]))
            if np.any(hl[[0,2]]<old_center-half) or np.any(hh[[0,2]]>old_center+half):old_out+=1
        bounds.append(dict(composition_index=ci,body_bounds=[bl.tolist(),bh.tolist()],head_bounds=[fl.tolist(),fh.tolist()],minimum_head_height_metres=mh))
        body_low=np.minimum(body_low,bl);body_high=np.maximum(body_high,bh);face_low=np.minimum(face_low,fl);face_high=np.maximum(face_high,fh);height_min=min(height_min,mh)
        if ci%8==7:print('completed',ci+1,'of96 compositions',flush=True)
    margin=plan['margin_factor'];scale=float(max((face_high-face_low)[[0,2]])*margin);minimum_resolution=180*scale/height_min
    candidates=[dict(resolution=r,minimum_head_region_height_pixels=r*height_min/scale,passes_180_pixels=r>=minimum_resolution) for r in plan['resolution_candidates']]
    selected=next((c['resolution'] for c in candidates if c['passes_180_pixels']),None)
    bc=(body_low+body_high)/2;fc=(face_low+face_high)/2
    # Blender orthographic scale is horizontal for this portrait aspect: enforce both width and height.
    body_width=float(max(body_high[0]-body_low[0],(body_high[2]-body_low[2])*480/600)*margin)
    save('all_composition_geometry_v1.json',dict(status='PASS_ACTUAL_GEOMETRY_SHARED_FRAMING',compositions=96,frames_per_composition=60,actual_mesh_frame_evaluations=5760,
        vertices_per_mesh=len(mesh.data.vertices),head_ROI_vertices=int(roi.sum()),composition_bounds=bounds,body_union_bounds=[body_low.tolist(),body_high.tolist()],head_union_bounds=[face_low.tolist(),face_high.tolist()],
        reference_parity_max_vertex_metres=maxvertex,old_single_pair_face_camera_out_of_frame_count=old_out,
        minimum_head_height_metres=height_min,face_scale=scale,face_camera_location=[float(fc[0]),float(face_low[1]-1.5),float(fc[2])],
        shared_camera_rotation_euler=[math.pi/2,0,0],face_resolution_candidates=candidates,selected_face_resolution=selected,
        body_resolution=[480,600],body_orthographic_width=body_width,body_camera_location=[float(bc[0]),float(body_low[1]-3),float(bc[2])],
        framing_margin_factor=margin,fixed_cameras=True,per_clip_zoom=False,camera_tracking=False,original_motion_preserved=True,
        render_calls=0,new_model_calls=0,new_updates=0,perceptibility_assessed=False,occlusion_assessed=False,coherence_assessed=False,
        elapsed_seconds=time.monotonic()-START))
    print('PASS geometry',time.monotonic()-START,'seconds; face resolution',selected,flush=True)
if __name__=='__main__':main()
