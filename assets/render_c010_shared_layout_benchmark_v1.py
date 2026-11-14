# -*- coding: utf-8 -*-
"""Twelve CPU stills with frozen shared cameras and canonical lighting."""
from pathlib import Path
import bpy,json,time,itertools,math
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/c010_shared_layout_benchmark_20261021';START=time.monotonic()
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def save(name,obj):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(obj,f,sort_keys=True,allow_nan=False)
def coordinates(mesh):
    obj=mesh.evaluated_get(bpy.context.evaluated_depsgraph_get());co=np.empty((len(obj.data.vertices),3),np.float32);obj.data.vertices.foreach_get('co',co.ravel());m=np.asarray(obj.matrix_world,float)
    return co.astype(float)@m[:3,:3].T+m[:3,3]
def budget():assert time.monotonic()-START<290 and not (OUT/'STOP.json').exists(),'CPU290s/STOP'
def main():
    assert bpy.app.background and bpy.app.version>=(5,2,0)
    plan=read('logs/c010_shared_layout_benchmark_20261021/render_plan_v1.json');projection=read(plan['camera_binding']['path'])['cameras']
    payload=read('logs/c010_unified_preview_20261021/render_payload_v1.json');scene=bpy.context.scene
    variants=['original','shuffled'];rigs=[bpy.data.objects['C010_'+v+'_rig'] for v in variants];meshes=[bpy.data.objects['C010_'+v+'_avatar'] for v in variants]
    originals=[(r.matrix_world.copy(),m.matrix_world.copy()) for r,m in zip(rigs,meshes)];shifts=[np.array([-.85,0,0]),np.array([.85,0,0])]
    channels=read('assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json')['channels']
    targets=[[next(k for k in m.data.shape_keys.key_blocks if k.name==c['target'] or k.name.endswith('.'+c['target'])) for c in channels] for m in meshes]
    refs={};poses={};observed=('Bip01 Head','Bip01 L Hand','Bip01 R Hand')
    for frame in plan['frames']:
        scene.frame_set(frame);bpy.context.view_layer.update()
        for vi,mesh in enumerate(meshes):
            refs[(frame,vi)]=coordinates(mesh)-shifts[vi]
            poses[(frame,vi)]=np.array([list((rigs[vi].matrix_world@rigs[vi].pose.bones[n].matrix).translation) for n in observed])-shifts[vi]
    for rig,mesh,(rw,mw),shift in zip(rigs,meshes,originals,shifts):
        rw=rw.copy();mw=mw.copy();rw.translation-=Vector(shift);mw.translation-=Vector(shift);rig.matrix_world=rw;mesh.matrix_world=mw
    bpy.context.view_layer.update()
    # Canonical lighting is the same for both alternatives and both views; never follows the head.
    lights=[o for o in scene.objects if o.type=='LIGHT' and not o.hide_render]
    assert len(lights)==3
    light_state=[dict(name=o.name,matrix=[list(r) for r in o.matrix_world],energy=o.data.energy,size=o.data.size) for o in lights]
    for o in list(bpy.data.objects):
        if o.type=='MESH':o.hide_render=True
    camera_data=bpy.data.cameras.new('C010_shared_benchmark_camera');camera=bpy.data.objects.new('C010_shared_benchmark_camera',camera_data);scene.collection.objects.link(camera);scene.camera=camera;camera.data.type='ORTHO'
    scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.use_denoising=True;scene.cycles.seed=0;scene.cycles.use_animated_seed=False
    scene.render.threads_mode='FIXED';scene.render.threads=4;scene.render.resolution_percentage=100
    scene.render.pixel_aspect_x=scene.render.pixel_aspect_y=1
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB';scene.render.film_transparent=False
    assert scene.view_settings.view_transform=='AgX'
    rows=[];max_error=0;max_pose=0;minmargin=1;max_face=0
    head=rigs[0].data.bones['Bip01 Head'];hb={head.name}|{b.name for b in head.children_recursive};groups={g.index for g in meshes[0].vertex_groups if g.name in hb}
    roi=np.array([sum(g.weight for g in v.groups if g.group in groups) for v in meshes[0].data.vertices])>=.5;assert roi.sum()==2299
    frames_dir=OUT/'frames';frames_dir.mkdir()
    for frame,vi,kind in itertools.product(plan['frames'],range(2),('body','face')):
        budget();scene.frame_set(frame)
        for j,m in enumerate(meshes):m.hide_render=j!=vi
        config=projection[kind];camera.location=config['camera_location'];camera.rotation_euler=config['rotation_euler'];camera.data.ortho_scale=config['orthographic_scale'];camera.data.clip_start=config['clip_start'];camera.data.clip_end=config['clip_end']
        scene.render.resolution_x,scene.render.resolution_y=config['resolution'];scene.cycles.samples=4 if kind=='body' else 8
        bpy.context.view_layer.update();points=coordinates(meshes[vi]);error=float(np.max(np.linalg.norm(points-refs[(frame,vi)],axis=1)));max_error=max(max_error,error);assert error<1e-5
        pose=np.array([list((rigs[vi].matrix_world@rigs[vi].pose.bones[n].matrix).translation) for n in observed]);pose_error=float(np.max(np.linalg.norm(pose-poses[(frame,vi)],axis=1)));max_pose=max(max_pose,pose_error);assert pose_error<1e-5
        raw=payload['raw_face_coefficients'][frame-1];applied=np.clip(raw,0,1)
        for j in (20,21):applied[j]=min(max(raw[j],0)*.25,.20)
        face_error=max(abs(k.value-v) for k,v in zip(targets[vi],applied));max_face=max(max_face,float(face_error));assert face_error<1e-6
        region=points if kind=='body' else points[roi];low=region.min(axis=0);high=region.max(axis=0);projected=[world_to_camera_view(scene,camera,Vector(x)) for x in itertools.product(*[(low[j],high[j]) for j in range(3)])]
        margin=min(min(p.x,p.y,1-p.x,1-p.y) for p in projected);assert margin>0;minmargin=min(minmargin,margin)
        assert [dict(name=o.name,matrix=[list(r) for r in o.matrix_world],energy=o.data.energy,size=o.data.size) for o in lights]==light_state
        name=f'{variants[vi]}_{kind}_{frame:03}.png';scene.render.filepath=str(frames_dir/name);assert not Path(scene.render.filepath).exists()
        t=time.monotonic();assert bpy.ops.render.render.poll();bpy.ops.render.render(write_still=True);elapsed=time.monotonic()-t
        rows.append(dict(variant=variants[vi],kind=kind,frame=frame,path=str((frames_dir/name).relative_to(ROOT)).replace('\\','/'),elapsed_seconds=elapsed,resolution=config['resolution'],samples=scene.cycles.samples,minimum_NDC_margin=margin,vertex_recenter_error_metres=error,pose_error_metres=pose_error,face_value_error=float(face_error)))
    assert len(rows)==12
    # A disposable stage backup; the source scene is never saved over.
    scene.frame_set(1);bpy.context.view_layer.update();assert bpy.ops.wm.save_as_mainfile.poll();bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'shared_layout_benchmark_scene_v1.blend'),check_existing=False)
    save('render_receipt_v1.json',dict(status='TWELVE_FIXED_SHARED_LAYOUT_RENDERS_COMPLETE',version=bpy.app.version_string,rows=rows,
        frames=plan['frames'],variants=variants,source='1_wayne_0_111_111',recipe='x0',expression_seed=144123,gesture_seeds=[144123,244123],
        light_state=light_state,relative_lighting_identical=True,cameras_identical_across_variants=True,only_static_translation_removed=True,
        max_vertex_recenter_error_metres=max_error,max_head_hand_error_metres=max_pose,max_face_value_error=max_face,minimum_NDC_margin=minmargin,
        view_transform=scene.view_settings.view_transform,look=scene.view_settings.look,exposure=scene.view_settings.exposure,gamma=scene.view_settings.gamma,
        CPU_threads=4,seed=0,animated_seed=False,elapsed_seconds=time.monotonic()-START,new_model_calls=0,new_updates=0,
        human_perceptibility_assessed=False,coherence_assessed=False,full_batch_started=False))
    print('RESULT '+json.dumps(dict(status='TWELVE_FIXED_SHARED_LAYOUT_RENDERS_COMPLETE',rendered=12,elapsed_seconds=time.monotonic()-START)),flush=True)
if __name__=='__main__':main()
