# -*- coding: utf-8 -*-
"""Actual disposable Blender geometry, all24 compositions, zero image renders."""
from pathlib import Path
import itertools
import json
import math
import runpy
import time

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from bpy_extras.object_utils import world_to_camera_view

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_E9_display_transfer_20261021'
START=time.monotonic()


def read(path):
    return json.loads((ROOT/path).read_text('utf8'))


def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)


def budget():
    assert time.monotonic()-START<230 and not (OUT/'STOP.json').exists()


def main():
    assert bpy.app.background and bpy.app.version>=(5,2,0)
    plan=read('logs/c010_E9_display_transfer_20261021/geometry_plan_v1.json')
    cameras=read(plan['camera_binding']['path'])['cameras']
    helper=runpy.run_path(str(ROOT/plan['mapping_helper_binding']['path']))
    mapping=helper['bone_map'](); oriented=helper['oriented_frame']
    assert mapping==plan['mapping']
    scene=bpy.context.scene
    rig=bpy.data.objects['C010_original_rig'];mesh=bpy.data.objects['C010_original_avatar']
    rig.animation_data_clear();mesh.animation_data_clear();mesh.data.shape_keys.animation_data_clear()
    rw=rig.matrix_world.copy();mw=mesh.matrix_world.copy()
    rw.translation-=Vector((-.85,0,0));mw.translation-=Vector((-.85,0,0))
    rig.matrix_world=rw;mesh.matrix_world=mw
    rig.hide_viewport=False;rig.hide_set(False);mesh.hide_viewport=False;mesh.hide_set(False)
    bpy.context.view_layer.update()
    keys=mesh.data.shape_keys.key_blocks
    channels=read(plan['channel_binding']['path'])['channels']
    targets=[next(k for k in keys if k.name==c['target'] or k.name.endswith('.'+c['target'])) for c in channels]
    assert len({k.name for k in targets})==51
    for k in keys:k.value=0
    assert all(name in rig.pose.bones for name in mapping)
    order=sorted(rig.pose.bones,key=lambda b:len(b.parent_recursive))
    rest={b.name:rig.matrix_world@b.matrix_local for b in rig.data.bones}
    inv=rig.matrix_world.inverted()
    for b in order:b.rotation_mode='QUATERNION';b.matrix_basis=Matrix.Identity(4)
    head=rig.data.bones['Bip01 Head']
    head_bones={head.name}|{b.name for b in head.children_recursive}
    groups={g.index for g in mesh.vertex_groups if g.name in head_bones}
    roi=np.array([sum(g.weight for g in v.groups if g.group in groups) for v in mesh.data.vertices])>=.5
    assert roi.sum()==2299
    with np.load(ROOT/plan['payload_binding']['path'],allow_pickle=False) as z:
        quats=z['quaternions'].copy();raw=z['raw_faces'].copy();display=z['display_faces'].copy()
    assert quats.shape==(12,60,88,4) and raw.shape==display.shape==(12,60,51)
    expected=np.clip(raw,0,1)
    expected[:,:,20:22]=np.minimum(np.maximum(raw[:,:,20:22],0)*.25,.20)
    assert np.array_equal(display,expected)
    camera_data=bpy.data.cameras.new('C010_E9_display_audit_camera')
    camera=bpy.data.objects.new('C010_E9_display_audit_camera',camera_data)
    scene.collection.objects.link(camera);scene.camera=camera;camera_data.type='ORTHO'
    scene.render.resolution_percentage=100;scene.render.pixel_aspect_x=scene.render.pixel_aspect_y=1
    max_angle=0.;max_face=0.;rows=[];mesh_contrasts=[];pose_count=0;projection_count=0
    C=Matrix(((1,0,0),(0,0,-1),(0,1,0)))
    for source in plan['sources']:
        budget();s=source['source_index'];nodes=source['nodes'];index={n['name']:i for i,n in enumerate(nodes)}
        align={}
        for target,name in mapping.items():
            b=rig.data.bones[target]
            if target=='Bip01 Head':align[target]=Matrix.Identity(3);continue
            children=[ch for ch in b.children if ch.name in mapping]
            if target.endswith('Hand'):children=[rig.data.bones[target.replace('Hand','Finger2')]]
            direction=(rig.matrix_world@(children[0].head_local if children else b.head_local))-(rig.matrix_world@(b.head_local if children else b.parent.head_local))
            descendants=[n for n in nodes if n['parent']==index[name]]
            assert descendants
            source_direction=C@Vector(descendants[0]['offset'])
            if source_direction.length<1e-5:source_direction=C@Vector(nodes[index[name]]['offset'])
            align[target]=oriented(source_direction,Vector((0,-1,0)))@oriented(direction,Vector((0,-1,0))).transposed()
        for body_index in (2*s,2*s+1):
            first_head=None
            for face_index in (2*s,2*s+1):
                composition=next(c for c in plan['compositions'] if c['body_index']==body_index and c['face_index']==face_index)
                margins={'body':[],'face':[]};heights=[];front=[];heads=[]
                for frame in range(60):
                    budget();scene.frame_set(frame+1)
                    poses={};rotations={}
                    for b in order:
                        if b.name in mapping:
                            rotation=Quaternion(quats[body_index,frame,index[mapping[b.name]]]).to_matrix()@align[b.name]@rest[b.name].to_quaternion().to_matrix()
                            rotations[b.name]=rotation
                            position=rest[b.name].translation.copy() if b.parent is None else (rig.matrix_world@poses[b.parent.name])@(rest[b.parent.name].inverted()@rest[b.name].translation)
                            world=rotation.to_4x4()@Matrix.Diagonal((.01,.01,.01,1));world.translation=position
                            desired=inv@world
                        elif b.parent is None or any(w in b.name for w in ('Thigh','Calf','Foot','Toe')):
                            desired=inv@rest[b.name]
                        else:desired=None
                        kw={} if b.parent is None else dict(parent_matrix=poses[b.parent.name],parent_matrix_local=b.parent.bone.matrix_local)
                        b.matrix_basis=Matrix.Identity(4) if desired is None else b.bone.convert_local_to_pose(desired,b.bone.matrix_local,invert=True,**kw)
                        poses[b.name]=b.bone.convert_local_to_pose(b.matrix_basis,b.bone.matrix_local,**kw)
                    values=display[face_index,frame]
                    for key,value in zip(targets,values):key.value=float(value)
                    bpy.context.view_layer.update()
                    error=max(abs(key.value-value) for key,value in zip(targets,values));max_face=max(max_face,float(error));assert error<1e-6
                    for name,rotation in rotations.items():
                        angle=(rig.matrix_world@rig.pose.bones[name].matrix).to_quaternion().rotation_difference(rotation.to_quaternion()).angle
                        if angle>math.pi:angle=2*math.pi-angle
                        max_angle=max(max_angle,abs(angle));assert abs(angle)<.003
                    evaluated=mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
                    evaluated_mesh=evaluated.to_mesh()
                    try:
                        assert len(evaluated_mesh.vertices)==len(roi)
                        coordinates=np.empty((len(roi),3),np.float32)
                        evaluated_mesh.vertices.foreach_get('co',coordinates.ravel())
                        matrix=np.asarray(evaluated.matrix_world,float)
                        points=coordinates.astype(float)@matrix[:3,:3].T+matrix[:3,3]
                    finally:evaluated.to_mesh_clear()
                    assert np.isfinite(points).all();heads.append(points[roi].astype(np.float32));pose_count+=1
                    for view in ('body','face'):
                        cfg=cameras[view]
                        camera.location=cfg['camera_location'];camera.rotation_euler=cfg['rotation_euler']
                        camera_data.ortho_scale=cfg['orthographic_scale'];camera_data.clip_start=cfg['clip_start'];camera_data.clip_end=cfg['clip_end']
                        scene.render.resolution_x,scene.render.resolution_y=cfg['resolution']
                        bpy.context.view_layer.update()
                        region=points if view=='body' else points[roi]
                        lo=region.min(axis=0);hi=region.max(axis=0)
                        projected=[world_to_camera_view(scene,camera,Vector(x)) for x in itertools.product(*[(lo[j],hi[j]) for j in range(3)])]
                        margins[view].append(float(min(min(p.x,p.y,1-p.x,1-p.y) for p in projected)));projection_count+=1
                        if view=='face':
                            heights.append(float((max(p.y for p in projected)-min(p.y for p in projected))*cfg['resolution'][1]))
                    actual_head=rig.matrix_world@rig.pose.bones['Bip01 Head'].matrix
                    direction=actual_head.to_quaternion().to_matrix()@rest['Bip01 Head'].to_quaternion().to_matrix().transposed()@Vector((0,-1,0))
                    to_camera=(camera.location-actual_head.translation).normalized()
                    front.append(float(direction.normalized().dot(to_camera)))
                heads=np.asarray(heads)
                if first_head is None:first_head=heads
                else:
                    delta=heads.astype(float)-first_head.astype(float)
                    camera_rotation=np.asarray(camera.matrix_world.to_3x3(),float)
                    camera_delta=delta@camera_rotation
                    cfg=cameras['face'];scale=cfg['resolution'][0]/cfg['orthographic_scale']
                    pixel_square=np.sum(camera_delta[:,:,:2]**2,axis=-1)*scale**2
                    mesh_contrasts.append(dict(source_index=s,clip=source['clip'],body_index=body_index,
                        comparison='Same body seed, expression seed144123 vs244123, both existing display transfer.',
                        head_vertex_world_displacement_RMS_mm=float(np.sqrt(np.mean(np.sum(delta**2,axis=-1)))*1000),
                        projected_head_vertex_displacement_RMS_pixels=float(np.sqrt(pixel_square.mean())),
                        per_frame_projected_RMS_pixels=np.sqrt(pixel_square.mean(axis=1)).tolist(),
                        zero_projected_displacement_frames=int((pixel_square.max(axis=1)==0).sum()),
                        perceptibility_accepted=False,occlusion_tested=False))
                rows.append(dict(composition_id=composition['composition_id'],source_index=s,clip=source['clip'],
                    body_index=body_index,face_index=face_index,frames=60,
                    minimum_NDC_margins={view:min(values) for view,values in margins.items()},
                    camera_margin_above_005={view:min(values)>.05 for view,values in margins.items()},
                    minimum_head_ROI_AABB_height_pixels=min(heights),minimum_front_direction_cosine=min(front),
                    frames_front_proxy_cosine_below_zero=sum(v<0 for v in front),
                    projection_and_front_are_visibility_proxies_only=True))
            print('SOURCE_BODY_DONE '+str(s)+'/'+str(body_index),flush=True)
        (OUT/'progress.next.json').write_text(json.dumps(dict(completed_sources=s+1,poses=pose_count,projections=projection_count,elapsed_seconds=time.monotonic()-START)),'utf8')
        (OUT/'progress.next.json').replace(OUT/'progress.json')
    assert pose_count==1440 and projection_count==2880 and len(rows)==24 and len(mesh_contrasts)==12
    save('actual_geometry_verification_v1.json',dict(status='COMPLETE_ACTUAL_GEOMETRY_NO_RENDER',Blender_version=bpy.app.version_string,
        frames_per_composition=60,compositions=24,poses=pose_count,projections=projection_count,head_ROI_vertices=int(roi.sum()),
        mapped_bones=len(mapping),target_rig_bones=len(rig.pose.bones),target_shape_keys=[k.name for k in targets],
        max_mapped_angle_error_radians=max_angle,max_face_value_error=max_face,rows=rows,mesh_contrasts=mesh_contrasts,
        all_body_camera_margin_above_005=all(row['camera_margin_above_005']['body'] for row in rows),
        all_face_camera_margin_above_005=all(row['camera_margin_above_005']['face'] for row in rows),
        scene_saved=False,render_calls=0,new_model_calls=0,new_updates=0,ratings=0,
        visual_review_completed=False,human_study_ready=False,
        limits=['No rasterized image, lighting, texture, occlusion, naturalness, lip-sync or perceptibility assessment.',
                'Projected same-body expression vertex displacement can exist below a perceptual threshold; no such threshold was applied.'],
        elapsed_seconds=time.monotonic()-START))
    print('RESULT '+json.dumps(dict(status='COMPLETE_ACTUAL_GEOMETRY_NO_RENDER',poses=pose_count,projections=projection_count,seconds=time.monotonic()-START)),flush=True)


if __name__=='__main__':main()
