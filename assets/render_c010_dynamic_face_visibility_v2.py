# -*- coding: utf-8 -*-
"""Fixed-camera real face renders of the existing pair; no pose or morph edits."""
from pathlib import Path
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
import numpy as np
import json,time,math,itertools

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_dynamic_face_visibility_retry1_20261021'
PREVIEW=ROOT/'logs/c010_unified_preview_20261021'
START=time.monotonic()

def budget():
    assert time.monotonic()-START<900 and not (OUT/'STOP.json').exists(),'CPU900-second/STOP'

def save(name,obj):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False)

def coordinates(mesh,evaluated=False):
    obj=mesh.evaluated_get(bpy.context.evaluated_depsgraph_get()) if evaluated else mesh
    co=np.empty((len(obj.data.vertices),3),dtype=np.float32);obj.data.vertices.foreach_get('co',co.ravel())
    matrix=np.asarray(obj.matrix_world,dtype=float)
    return co.astype(float)@matrix[:3,:3].T+matrix[:3,3]

def main():
    assert bpy.app.background and bpy.app.version>=(5,2,0)
    plan=json.loads((OUT/'render_plan_v1.json').read_text('utf8'))
    payload=json.loads((PREVIEW/'render_payload_v1.json').read_text('utf8'))
    old=json.loads((PREVIEW/'retarget_and_display_receipt_v1.json').read_text('utf8'))
    channels=json.loads((ROOT/'assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json').read_text('utf8'))['channels']
    scene=bpy.context.scene
    rigs=[bpy.data.objects['C010_'+v+'_rig'] for v in ('original','shuffled')]
    meshes=[bpy.data.objects['C010_'+v+'_avatar'] for v in ('original','shuffled')]
    originals=[(r.matrix_world.copy(),m.matrix_world.copy()) for r,m in zip(rigs,meshes)]
    shifts=[Vector((-.85,0,0)),Vector((.85,0,0))]
    targets=[[next(k for k in m.data.shape_keys.key_blocks if k.name==c['target'] or k.name.endswith('.'+c['target'])) for c in channels] for m in meshes]
    # Use actual mapped shape-key influence support, not image content or a selected good frame.
    base=np.empty((len(meshes[0].data.vertices),3),dtype=np.float32)
    meshes[0].data.shape_keys.reference_key.data.foreach_get('co',base.ravel())
    deltas=[]
    for k in targets[0]:
        assert k.relative_key==meshes[0].data.shape_keys.reference_key,'Linear relative shape-key support'
        co=np.empty_like(base);k.data.foreach_get('co',co.ravel());deltas.append(co-base)
    deltas=np.asarray(deltas,dtype=float)
    # Anatomical head support excludes tiny unrelated whole-mesh shape-key noise.
    head=rigs[0].data.bones['Bip01 Head']
    head_bones={head.name}|{b.name for b in head.children_recursive}
    group_ids={g.index for g in meshes[0].vertex_groups if g.name in head_bones}
    head_weights=np.asarray([sum(g.weight for g in v.groups if g.group in group_ids) for v in meshes[0].data.vertices])
    roi=head_weights>=.5
    assert roi.sum()>50
    bounds=[];reference_world={};weight_rows=[]
    for frame in range(60):
        budget();scene.frame_set(frame+1);bpy.context.view_layer.update()
        raw=payload['raw_face_coefficients'][frame];expected=[min(max(v,0),1) for v in raw]
        for j in (20,21):expected[j]=min(max(raw[j],0)*.25,.20)
        weight_rows.append(expected)
        for vi,mesh in enumerate(meshes):
            assert max(abs(k.value-v) for k,v in zip(targets[vi],expected))<1e-6
            points=coordinates(mesh,True)-np.asarray(shifts[vi])
            reference_world[(frame,vi)]=points
            face=points[roi]
            bounds.append((face.min(axis=0),face.max(axis=0)))
    lows=np.min([b[0] for b in bounds],axis=0);highs=np.max([b[1] for b in bounds],axis=0)
    assert .10 < highs[2]-lows[2] < .65, 'Anatomical head support must not include whole body'
    center=(lows+highs)/2
    # Shared fixed field of view includes all60 frames of both variants with declared40% margin.
    scale=float(max(highs[0]-lows[0],highs[2]-lows[2])*1.40)
    camera_data=bpy.data.cameras.new('C010_fixed_face_camera')
    camera=bpy.data.objects.new('C010_fixed_face_camera',camera_data);scene.collection.objects.link(camera)
    camera.location=Vector((float(center[0]),float(lows[1]-1.5),float(center[2])))
    camera.rotation_euler=Vector((0,1,0)).to_track_quat('-Z','Y').to_euler()
    camera.data.type='ORTHO';camera.data.ortho_scale=scale;scene.camera=camera
    scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=8;scene.cycles.use_denoising=True
    scene.render.threads_mode='FIXED';scene.render.threads=4
    scene.render.resolution_x=480;scene.render.resolution_y=480;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB';scene.render.fps=15
    original_light_state=[dict(name=o.name,matrix=[list(r) for r in o.matrix_world],energy=o.data.energy) for o in scene.objects if o.type=='LIGHT' and not o.hide_render]
    assert scene.view_settings.view_transform=='AgX'
    def restore():
        for rig,mesh,(rw,mw) in zip(rigs,meshes,originals):
            rig.matrix_world=rw;mesh.matrix_world=mw
        bpy.context.view_layer.update()
    def activate(vi):
        restore()
        for j,mesh in enumerate(meshes):mesh.hide_render=(j!=vi)
        rig,mesh=rigs[vi],meshes[vi]
        rw,mw=originals[vi]
        rw=rw.copy();mw=mw.copy();rw.translation-=shifts[vi];mw.translation-=shifts[vi]
        rig.matrix_world=rw;mesh.matrix_world=mw;bpy.context.view_layer.update()
    views=[];max_recenter_error=0;minimum_footprint=math.inf;min_margin=1
    frames_dir=OUT/'face_frames';frames_dir.mkdir()
    scene.frame_set(1);activate(0)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'face_closeup_first_variant_scene_v1.blend'),check_existing=False)
    save('fixed_camera_plan_v1.json',dict(status='FIXED_COMMON_CAMERA_FROM_ALL60_FRAMES_BOTH_VARIANTS',
        camera_location=list(camera.location),camera_rotation_euler=list(camera.rotation_euler),orthographic_scale=scale,
        frame_union_bounds=[lows.tolist(),highs.tolist()],mapped_face_support_vertices=int(roi.sum()),resolution=[480,480],
        ROI_definition='At least50percent combined skin weight on Head and its facial descendants, excluding Neck/body; all frames used',
        camera_tracking=False,pose_stabilization=False,only_static_avatar_translation_removed=[list(v) for v in shifts],
        light_state=original_light_state,relative_light_identical_for_closeups=True,
        source_display_transfer=payload['display_transfer'],source_body_panels_reused=True,
        engineering_minimum_face_height_pixels=180,not_a_perceptual_acceptance_criterion=True))
    for frame in range(60):
        scene.frame_set(frame+1)
        for vi,variant in enumerate(('original','shuffled')):
            budget();activate(vi)
            points=coordinates(meshes[vi],True)
            error=float(np.abs(points-reference_world[(frame,vi)]).max())
            max_recenter_error=max(max_recenter_error,error);assert error<1e-5,'Static centering changed actual animation'
            expected=weight_rows[frame]
            assert max(abs(k.value-v) for k,v in zip(targets[vi],expected))<1e-6
            for name,expected_position in old['head_and_hand_motion'][frame]['avatars'][vi].items():
                actual=(rigs[vi].matrix_world@rigs[vi].pose.bones[name].matrix).translation
                assert (actual-Vector(expected_position)).length<1e-5,'Pose preserved after static centering'
            low=points[roi].min(axis=0);high=points[roi].max(axis=0)
            projected=[world_to_camera_view(scene,camera,Vector(v)) for v in itertools.product(*zip(low,high))]
            x=[v.x for v in projected];y=[v.y for v in projected]
            width=(max(x)-min(x))*480;height=(max(y)-min(y))*480
            margin=min(min(x),min(y),1-max(x),1-max(y))
            assert margin>0 and height>=180,'Actual face support clipped or too small for engineering target'
            minimum_footprint=min(minimum_footprint,height);min_margin=min(min_margin,margin)
            views.append(dict(frame_1based=frame+1,variant=variant,face_width_px=width,face_height_px=height,minimum_normalized_margin=margin))
            scene.render.filepath=str(frames_dir/f'{variant}_{frame+1:03}.png')
            bpy.ops.render.render(write_still=True)
    weights=np.asarray(weight_rows)
    masks={}
    for family,test in [('mouth_jaw',lambda n:n.startswith('mouth') or n.startswith('jaw')),
                        ('eyes',lambda n:n.startswith('eye'))]:
        indices=[i for i,c in enumerate(channels) if test(c['source'])]
        # Actual unskinned linear morph displacement from existing shape-key values, not a new model output.
        positions=np.einsum('tk,kvc->tvc',weights[:,indices],deltas[indices])
        extent=np.linalg.norm(positions[:,roi]-positions[0,roi],axis=-1)*.01
        masks[family]=dict(max_vertex_change_from_frame1_m=float(extent.max()),
            max_coefficient_temporal_range=float(np.ptp(weights[:,indices],axis=0).max()),
            expression_geometry_changes=bool(extent.max()>1e-6))
    assert all(v['expression_geometry_changes'] for v in masks.values())
    save('dynamic_face_render_receipt_v1.json',dict(status='PASS_DYNAMIC_FACE_RENDER_AND_NUMERIC_VISIBILITY',
        version=bpy.app.version_string,frames_per_variant=60,fps=15,rendered_face_frames=120,
        fixed_camera=True,head_motion_retained=True,shared_relative_lighting=True,
        face_anchor_identical_all_frames=True,display_transfer_unchanged=True,
        max_canonical_world_vertex_difference_m=max_recenter_error,minimum_face_height_pixels=minimum_footprint,
        minimum_normalized_margin=min_margin,view_measurements=views,morph_change_diagnostics=masks,
        no_source_animation_or_model_edit=True,no_frame_selection=True,no_new_motion=True,
        human_perceptibility_not_measured=True,coherence_not_measured=True,human_study_ready=False,
        CPU_renderer='Cycles CPU,4threads,8samples',elapsed_seconds=time.monotonic()-START,
        new_model_calls=0,new_updates=0))
    print('C010_DYNAMIC_FACE='+json.dumps(dict(status='COMPLETE_120_FIXED_CAMERA_FACE_FRAMES',minimum_face_height_px=minimum_footprint,
        mouth_change=masks['mouth_jaw'],eye_change=masks['eyes'])))

if __name__=='__main__':main()
