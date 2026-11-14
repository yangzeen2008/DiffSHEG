# -*- coding: utf-8 -*-
"""One original trial: real 240 CPU frames with frozen common presentation."""
from pathlib import Path
import bpy,json,runpy,time,itertools,math
import numpy as np
from mathutils import Matrix,Quaternion,Vector
from bpy_extras.object_utils import world_to_camera_view
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/c010_first_manifest_trial_20261021';START=time.monotonic()
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,sort_keys=True,allow_nan=False)
def budget():assert time.monotonic()-START<1180 and not (OUT/'STOP.json').exists(),'CPU1180s/STOP'
def coordinates(mesh):
    obj=mesh.evaluated_get(bpy.context.evaluated_depsgraph_get());co=np.empty((len(obj.data.vertices),3),np.float32);obj.data.vertices.foreach_get('co',co.ravel());m=np.asarray(obj.matrix_world,float)
    return co.astype(float)@m[:3,:3].T+m[:3,3]
def main():
    assert bpy.app.background and bpy.app.version>=(5,2,0)
    plan=read('logs/c010_first_manifest_trial_20261021/render_plan_v1.json');old=read(plan['integration_plan_binding']['path']);cameras=read(plan['camera_binding']['path'])['cameras'];bounds=read(plan['geometry_binding']['path'])['composition_bounds']
    helper=runpy.run_path(str(ROOT/'assets/render_c010_unified_preview_v1.py'));mapping=helper['bone_map']();oriented=helper['oriented_frame'];scene=bpy.context.scene
    rig=bpy.data.objects['C010_original_rig'];mesh=bpy.data.objects['C010_original_avatar'];rig.animation_data_clear();mesh.animation_data_clear();mesh.data.shape_keys.animation_data_clear()
    rw=rig.matrix_world.copy();mw=mesh.matrix_world.copy();rw.translation-=Vector((-.85,0,0));mw.translation-=Vector((-.85,0,0));rig.matrix_world=rw;mesh.matrix_world=mw;bpy.context.view_layer.update()
    for o in list(bpy.data.objects):
        if o.type=='MESH':o.hide_render=o!=mesh
    mesh.hide_viewport=False;mesh.hide_set(False);rig.hide_viewport=False;rig.hide_set(False)
    names=read('assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json')['channels'];keys=mesh.data.shape_keys.key_blocks
    targets=[next(k for k in keys if k.name==c['target'] or k.name.endswith('.'+c['target'])) for c in names]
    for k in keys:k.value=0
    order=sorted(rig.pose.bones,key=lambda b:len(b.parent_recursive));rest={b.name:rig.matrix_world@b.matrix_local for b in rig.data.bones};inv=rig.matrix_world.inverted()
    for b in order:b.rotation_mode='QUATERNION';b.matrix_basis=Matrix.Identity(4)
    nodes=old['sources'][0]['nodes'];index={n['name']:i for i,n in enumerate(nodes)};align={};C=Matrix(((1,0,0),(0,0,-1),(0,1,0)))
    for target,source in mapping.items():
        b=rig.data.bones[target]
        if target=='Bip01 Head':align[target]=Matrix.Identity(3);continue
        children=[c for c in b.children if c.name in mapping]
        if target.endswith('Hand'):children=[rig.data.bones[target.replace('Hand','Finger2')]]
        direction=(rig.matrix_world@(children[0].head_local if children else b.head_local))-(rig.matrix_world@(b.head_local if children else b.parent.head_local))
        sc=[n for n in nodes if n['parent']==index[source]];assert sc;sd=C@Vector(sc[0]['offset'])
        if sd.length<1e-5:sd=C@Vector(nodes[index[source]]['offset'])
        align[target]=oriented(sd,Vector((0,-1,0)))@oriented(direction,Vector((0,-1,0))).transposed()
    with np.load(ROOT/plan['geometry_inputs_binding']['path'],allow_pickle=False) as z:qs=z['quaternions'];faces=z['raw_faces']
    head=rig.data.bones['Bip01 Head'];hb={head.name}|{b.name for b in head.children_recursive};groups={g.index for g in mesh.vertex_groups if g.name in hb}
    roi=np.array([sum(g.weight for g in v.groups if g.group in groups) for v in mesh.data.vertices])>=.5;assert roi.sum()==2299
    max_angle=0;max_face=0
    def apply(frame,side):
        nonlocal max_angle,max_face
        row=plan['alternatives'][side];q=qs[row['gesture_index'],frame];raw=faces[row['expression_index'],frame];poses={};rotations={}
        for b in order:
            if b.name in mapping:
                rotation=Quaternion(q[index[mapping[b.name]]]).to_matrix()@align[b.name]@rest[b.name].to_quaternion().to_matrix();rotations[b.name]=rotation
                position=rest[b.name].translation.copy() if b.parent is None else (rig.matrix_world@poses[b.parent.name])@(rest[b.parent.name].inverted()@rest[b.name].translation)
                world=rotation.to_4x4()@Matrix.Diagonal((.01,.01,.01,1));world.translation=position;desired=inv@world
            elif b.parent is None or any(w in b.name for w in ('Thigh','Calf','Foot','Toe')):desired=inv@rest[b.name]
            else:desired=None
            kw={} if b.parent is None else dict(parent_matrix=poses[b.parent.name],parent_matrix_local=b.parent.bone.matrix_local)
            b.matrix_basis=Matrix.Identity(4) if desired is None else b.bone.convert_local_to_pose(desired,b.bone.matrix_local,invert=True,**kw)
            poses[b.name]=b.bone.convert_local_to_pose(b.matrix_basis,b.bone.matrix_local,**kw)
        values=np.clip(raw,0,1)
        for j in (20,21):values[j]=min(max(raw[j],0)*.25,.20)
        for key,value in zip(targets,values):key.value=float(value)
        bpy.context.view_layer.update();error=max(abs(k.value-v) for k,v in zip(targets,values));max_face=max(max_face,float(error));assert error<1e-6
        for name,rotation in rotations.items():
            angle=(rig.matrix_world@rig.pose.bones[name].matrix).to_quaternion().rotation_difference(rotation.to_quaternion()).angle
            if angle>math.pi:angle=2*math.pi-angle
            max_angle=max(max_angle,abs(angle));assert abs(angle)<.003
        return coordinates(mesh)
    # Every actual pose is checked against the prior all-composition audit before the first render.
    preflight=[]
    for side in ('left','right'):
        lows=np.full(3,np.inf);highs=-lows;fl=lows.copy();fh=highs.copy()
        for frame in range(60):
            budget();points=apply(frame,side);assert np.isfinite(points).all();lows=np.minimum(lows,points.min(axis=0));highs=np.maximum(highs,points.max(axis=0));fl=np.minimum(fl,points[roi].min(axis=0));fh=np.maximum(fh,points[roi].max(axis=0))
        expected=bounds[plan['alternatives'][side]['composition_index']];err=max(float(np.max(np.abs(np.array(expected['body_bounds'])-np.array([lows,highs])))),float(np.max(np.abs(np.array(expected['head_bounds'])-np.array([fl,fh])))))
        assert err<1e-5,err;preflight.append(dict(side=side,body_bounds=[lows.tolist(),highs.tolist()],head_bounds=[fl.tolist(),fh.tolist()],max_prior_geometry_bound_error_metres=err))
    save('geometry_preflight_v1.json',dict(status='PASS_ALL120_POSES_BEFORE_RENDER',poses=120,prior_geometry_checks=preflight,max_mapped_angle_error_radians=max_angle,max_face_value_error=max_face))
    lights=[o for o in scene.objects if o.type=='LIGHT' and not o.hide_render];assert len(lights)==3
    def light_state():return [dict(name=o.name,matrix=[list(r) for r in o.matrix_world],energy=o.data.energy,size=o.data.size) for o in lights]
    lighting=light_state();cd=bpy.data.cameras.new('C010_first_trial_common_camera');cam=bpy.data.objects.new('C010_first_trial_common_camera',cd);scene.collection.objects.link(cam);scene.camera=cam;cd.type='ORTHO'
    scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.use_denoising=True;scene.cycles.seed=0;scene.cycles.use_animated_seed=False
    scene.render.threads_mode='FIXED';scene.render.threads=4;scene.render.resolution_percentage=100;scene.render.pixel_aspect_x=scene.render.pixel_aspect_y=1
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB';scene.render.film_transparent=False;scene.render.fps=15
    assert (scene.view_settings.view_transform,scene.view_settings.look,scene.view_settings.exposure,scene.view_settings.gamma)==('AgX','AgX - Medium High Contrast',0,1)
    (OUT/'frames').mkdir();rows=[];observations=[];minmargin=1
    for frame in range(60):
        budget();scene.frame_set(frame+1)
        for side in ('left','right'):
            points=apply(frame,side);poses={n:list((rig.matrix_world@rig.pose.bones[n].matrix).translation) for n in ('Bip01 Head','Bip01 L Hand','Bip01 R Hand')};observations.append(dict(frame=frame+1,side=side,head_and_hands=poses))
            for kind in ('body','face'):
                budget();cfg=cameras[kind];cam.location=cfg['camera_location'];cam.rotation_euler=cfg['rotation_euler'];cd.ortho_scale=cfg['orthographic_scale'];cd.clip_start=cfg['clip_start'];cd.clip_end=cfg['clip_end'];scene.render.resolution_x,scene.render.resolution_y=cfg['resolution'];scene.cycles.samples=4 if kind=='body' else 8;bpy.context.view_layer.update()
                region=points if kind=='body' else points[roi];lo=region.min(axis=0);hi=region.max(axis=0);proj=[world_to_camera_view(scene,cam,Vector(x)) for x in itertools.product(*[(lo[j],hi[j]) for j in range(3)])];margin=min(min(p.x,p.y,1-p.x,1-p.y) for p in proj);assert margin>0;minmargin=min(minmargin,margin)
                assert light_state()==lighting
                path=OUT/'frames'/f'{side}_{kind}_{frame+1:03}.png';assert not path.exists();scene.render.filepath=str(path)
                t=time.monotonic();assert bpy.ops.render.render.poll();bpy.ops.render.render(write_still=True);elapsed=time.monotonic()-t
                rows.append(dict(frame=frame+1,side=side,view=kind,path=path.relative_to(ROOT).as_posix(),resolution=cfg['resolution'],samples=scene.cycles.samples,elapsed_seconds=elapsed,minimum_NDC_margin=margin))
        if (frame+1)%5==0:print('PROGRESS '+json.dumps(dict(completed_frames=frame+1,rendered_images=len(rows),elapsed_seconds=time.monotonic()-START)),flush=True)
    save('render_receipt_v1.json',dict(status='COMPLETE_ONE_FROZEN_TRIAL_240_IMAGES',trial_id=plan['trial_id'],rows=rows,head_hand_observations=observations,
        frames=60,fps=15,rendered_images=240,light_state=lighting,CPU_threads=4,seed=0,animated_seed=False,
        shared_cameras=True,shared_relative_lights=True,max_mapped_angle_error_radians=max_angle,max_face_value_error=max_face,minimum_NDC_margin=minmargin,
        display_transfer=plan['display_transfer'],elapsed_seconds=time.monotonic()-START,new_model_calls=0,new_updates=0,ratings=0,coherence_assessed=False,full_48_trial_batch_started=False))
    print('RESULT '+json.dumps(dict(status='COMPLETE_ONE_FROZEN_TRIAL_240_IMAGES',images=240,elapsed_seconds=time.monotonic()-START)),flush=True)
if __name__=='__main__':main()
