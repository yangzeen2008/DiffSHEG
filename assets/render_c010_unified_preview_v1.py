# -*- coding: utf-8 -*-
"""Bake two existing face/body compositions in copied Rocketbox rigs; CPU rendering."""
import bpy
from mathutils import Matrix, Quaternion, Vector
from pathlib import Path
import json, math, sys, time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_unified_preview_20261021'
START=time.monotonic()


def budget():
    assert time.monotonic()-START<600 and not (OUT/'STOP.json').exists(), 'Preview600s/STOP'


def save(name,obj):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False)


def bone_map():
    result={'Bip01 Spine':'Spine','Bip01 Spine1':'Spine1','Bip01 Spine2':'Spine3',
            'Bip01 Neck':'Neck','Bip01 Head':'Head'}
    for side,full in (('L','Left'),('R','Right')):
        for target,src in (('Clavicle','Shoulder'),('UpperArm','Arm'),('Forearm','ForeArm'),('Hand','Hand')):
            result[f'Bip01 {side} {target}']=full+src
        for digit,finger in enumerate(('Thumb','Index','Middle','Ring','Pinky')):
            for segment in range(3):
                target=f'Bip01 {side} Finger{digit}'+('' if segment==0 else str(segment))
                result[target]=f'{full}Hand{finger}{segment+1}'
    return result


def oriented_frame(direction,forward):
    y=direction.normalized();z=forward-y*forward.dot(y)
    if z.length<1e-5:z=Vector((0,0,1))-y*y.z
    z.normalize();x=y.cross(z).normalized();z=x.cross(y).normalized()
    return Matrix((x,y,z)).transposed()


def main():
    assert bpy.app.background and bpy.app.version>=(5,2,0)
    p=json.loads((OUT/'render_payload_v1.json').read_text('utf8'))
    names=json.loads((ROOT/'assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json').read_text('utf8'))['channels']
    rig0=next(o for o in bpy.data.objects if o.type=='ARMATURE')
    mesh0=next(o for o in bpy.data.objects if o.type=='MESH' and o.data.shape_keys)
    assert len([o for o in bpy.data.objects if o.type=='ARMATURE'])==1
    scene=bpy.context.scene
    scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=8;scene.cycles.use_denoising=True
    scene.render.threads_mode='FIXED';scene.render.threads=4
    scene.render.resolution_x=1280;scene.render.resolution_y=800;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB'
    scene.render.fps=15;scene.frame_start=1;scene.frame_end=60
    scene.view_settings.view_transform='AgX';scene.view_settings.look='AgX - Medium High Contrast'
    scene.view_settings.exposure=0;scene.view_settings.gamma=1
    scene.world.use_nodes=True
    scene.world.node_tree.nodes.get('Background').inputs[0].default_value=(.16,.18,.21,1)
    scene.world.node_tree.nodes.get('Background').inputs[1].default_value=.35
    # Only owned copies are modified. Keep all source objects and hide them in the disposable scene.
    for o in list(bpy.data.objects):o.hide_render=True
    clay=bpy.data.materials.new('C010_body_clay');clay.use_nodes=True
    shader=clay.node_tree.nodes.get('Principled BSDF');shader.inputs['Base Color'].default_value=(.34,.36,.39,1);shader.inputs['Roughness'].default_value=.65
    for img in bpy.data.images:
        if img.source=='FILE' and not img.packed_file:
            candidate=ROOT/'assets/face_models/microsoft_rocketbox_female_adult_01_arkit'/Path(img.filepath).name
            if candidate.is_file():img.filepath=str(candidate)
    mapping=bone_map();src_index={n['name']:i for i,n in enumerate(p['source_nodes'])}
    assert all(n in rig0.pose.bones for n in mapping) and all(n in src_index for n in mapping.values())
    C=Matrix(((1,0,0),(0,0,-1),(0,1,0)))
    avatars=[]
    for vi,variant in enumerate(p['variants']):
        rig=rig0.copy();rig.data=rig0.data.copy();rig.animation_data_clear();rig.name='C010_'+variant['id']+'_rig';scene.collection.objects.link(rig)
        rig.hide_render=False;rig.hide_viewport=False;rig.hide_set(False)
        shift=Vector((-.85 if vi==0 else .85,0,0));rig.matrix_world=rig0.matrix_world.copy();rig.matrix_world.translation+=shift
        mesh=mesh0.copy();mesh.data=mesh0.data.copy();mesh.animation_data_clear();mesh.name='C010_'+variant['id']+'_avatar';scene.collection.objects.link(mesh)
        mesh.parent=rig if mesh0.parent==rig0 else None
        mesh.matrix_world=mesh0.matrix_world.copy();mesh.matrix_world.translation+=shift
        mesh.hide_render=False;mesh.hide_viewport=False;mesh.hide_set(False)
        if mesh.data.shape_keys.animation_data:mesh.data.shape_keys.animation_data_clear()
        for m in mesh.modifiers:
            if m.type=='ARMATURE':m.object=rig
        mesh.material_slots[0].material=clay
        keys=mesh.data.shape_keys.key_blocks
        targets=[next(k for k in keys if k.name==r['target'] or k.name.endswith('.'+r['target'])) for r in names]
        for k in keys:k.value=0
        rest={b.name:rig.matrix_world@b.matrix_local for b in rig.data.bones}
        align={}
        for target,source in mapping.items():
            b=rig.data.bones[target]
            if target=='Bip01 Head':align[target]=Matrix.Identity(3);continue
            children=[ch for ch in b.children if ch.name in mapping]
            if target.endswith('Hand'):children=[rig.data.bones[target.replace('Hand','Finger2')]]
            if children:target_direction=(rig.matrix_world@children[0].head_local)-(rig.matrix_world@b.head_local)
            else:target_direction=(rig.matrix_world@b.head_local)-(rig.matrix_world@b.parent.head_local)
            index=src_index[source]
            source_children=[n for n in p['source_nodes'] if n['parent']==index]
            assert source_children
            source_direction=C@Vector(source_children[0]['offset'])
            if source_direction.length<1e-5:source_direction=C@Vector(p['source_nodes'][index]['offset'])
            align[target]=oriented_frame(source_direction,Vector((0,-1,0)))@oriented_frame(target_direction,Vector((0,-1,0))).transposed()
        order=sorted(rig.pose.bones,key=lambda b:len(b.parent_recursive))
        for b in order:b.rotation_mode='QUATERNION';b.matrix_basis=Matrix.Identity(4)
        avatars.append(dict(rig=rig,mesh=mesh,keys=targets,rest=rest,align=align,order=order,variant=variant,shift=shift))
    bpy.context.view_layer.update()
    ledger=[];motion=[];max_angle_error=0;mesh_bounds=[]
    for frame in range(60):
        budget();scene.frame_set(frame+1)
        raw=p['raw_face_coefficients'][frame]
        applied=[min(max(v,0),1) for v in raw]
        for j in (20,21):applied[j]=min(max(raw[j],0)*.25,.20)
        ledger.append(dict(frame=frame,below0=sum(v<0 for v in raw),above1=sum(v>1 for v in raw),
            eye_values_adjusted=sum(abs(applied[j]-raw[j])>1e-9 for j in (20,21))))
        observations=[]
        for a in avatars:
            rig=a['rig'];rest=a['rest'];desired={}
            for b in a['order']:
                if b.name not in mapping:
                    # Static lower body; facial bones follow the generated head through identity local pose.
                    if any(word in b.name for word in ('Thigh','Calf','Foot','Toe')) or b.parent is None:
                        b.matrix=rig.matrix_world.inverted()@rest[b.name]
                    else:b.matrix_basis=Matrix.Identity(4)
                    bpy.context.view_layer.update();continue
                source=mapping[b.name]
                q=Quaternion(a['variant']['source_global_rotation_quaternions_wxyz'][frame][src_index[source]])
                rotation=q.to_matrix()@a['align'][b.name]@rest[b.name].to_quaternion().to_matrix()
                position=rest[b.name].translation.copy() if b.parent is None else (rig.matrix_world@b.parent.matrix)@(rest[b.parent.name].inverted()@rest[b.name].translation)
                desired_world=rotation.to_4x4()@Matrix.Diagonal((.01,.01,.01,1))
                desired_world.translation=position
                b.matrix=rig.matrix_world.inverted()@desired_world
                bpy.context.view_layer.update()
                actual=(rig.matrix_world@b.matrix).to_quaternion()
                err=actual.rotation_difference(rotation.to_quaternion()).angle
                if err>math.pi:err=2*math.pi-err
                max_angle_error=max(max_angle_error,abs(err))
                desired[b.name]=list(position)
            for b in a['order']:
                b.keyframe_insert('location',frame=frame+1);b.keyframe_insert('rotation_quaternion',frame=frame+1);b.keyframe_insert('scale',frame=frame+1)
            for k,v in zip(a['keys'],applied):k.value=v;k.keyframe_insert('value',frame=frame+1)
            bpy.context.view_layer.update()
            assert all(abs(k.value-v)<1e-6 for k,v in zip(a['keys'],applied))
            observations.append({n:list((rig.matrix_world@rig.pose.bones[n].matrix).translation-a['shift']) for n in ('Bip01 Head','Bip01 L Hand','Bip01 R Hand')})
            deps=bpy.context.evaluated_depsgraph_get();evaluated=a['mesh'].evaluated_get(deps)
            points=[evaluated.matrix_world@Vector(c) for c in evaluated.bound_box]
            assert all(math.isfinite(v) for point in points for v in point)
            mesh_bounds.append(dict(frame=frame,variant=a['variant']['id'],low=[min(p[j] for p in points) for j in range(3)],high=[max(p[j] for p in points) for j in range(3)]))
        assert all(abs(x.value-y.value)<1e-7 for x,y in zip(avatars[0]['keys'],avatars[1]['keys']))
        motion.append(dict(frame=frame,avatars=observations))
    # Quaternion-angle comparison in float Blender matrices is a numerical wiring check only.
    assert max_angle_error<.003, max_angle_error
    for a in avatars:
        actions=[a['rig'].animation_data.action,a['mesh'].data.shape_keys.animation_data.action]
        for action in actions:
            for layer in action.layers:
                for strip in layer.strips:
                    for bag in strip.channelbags:
                        for curve in bag.fcurves:
                            for point in curve.keyframe_points:point.interpolation='LINEAR'
    def aim(o,target):o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
    camera_data=bpy.data.cameras.new('C010_camera');camera=bpy.data.objects.new('C010_camera',camera_data);scene.collection.objects.link(camera)
    camera.hide_render=False;camera.data.type='ORTHO';camera.data.ortho_scale=3.4;camera.location=(0,-7,1.2);aim(camera,(0,0,1.10));scene.camera=camera
    for name,location,energy,size in [('key',(-3,-4,5),550,3),('fill',(4,-2,3),260,3),('rim',(0,3,4),450,2)]:
        light=bpy.data.lights.new('C010_'+name,'AREA');light.energy=energy;light.shape='DISK';light.size=size
        obj=bpy.data.objects.new('C010_'+name,light);scene.collection.objects.link(obj);obj.location=location;obj.hide_render=False;aim(obj,(0,0,1.1))
    scene.render.film_transparent=False;scene.frame_set(1);bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'paired_animation_v1.blend'),check_existing=False)
    save('retarget_and_display_receipt_v1.json',dict(status='BAKED_DIAGNOSTIC_PAIR_NOT_STUDY_READY',version=bpy.app.version_string,
        rig_bones=80,mapped_target_bones=len(mapping),mapping=mapping,frames=60,fps=15,
        face_anchor_identical_all_frames=True,head_source='Gesture composition source FK, including modeled Neck/Neck1; no face-seed head pose',
        head_scale=1,head_cap=None,smoothing=False,display_ledger=ledger,max_mapped_orientation_error_radians=max_angle_error,
        numerical_rotation_tolerance_radians=.003,tolerance_is_not_scientific_quality_acceptance=True,
        mesh_bounds=mesh_bounds,head_and_hand_motion=motion,renderer='Cycles CPU,4threads,8samples',
        raw_original_outputs_unchanged=True,source_hierarchy_motion_rows_read=False,
        retarget_limits=p['retarget_limits'],human_study_ready=False,new_model_calls=0,new_updates=0,audio=False))
    review=OUT/'review';review.mkdir()
    for frame in (1,30,60):
        budget();scene.frame_set(frame);scene.render.filepath=str(review/f'front_{frame:03}.png');bpy.ops.render.render(write_still=True)
    scene.frame_set(30);camera.location=(3.8,-6,1.6);aim(camera,(0,0,1.1));camera.data.ortho_scale=3.8
    scene.render.filepath=str(review/'threequarter_030.png');bpy.ops.render.render(write_still=True)
    camera.location=(0,-7,1.2);aim(camera,(0,0,1.10));camera.data.ortho_scale=3.4
    for index,a in enumerate(avatars):
        center=(a['rig'].matrix_world@a['rig'].pose.bones['Bip01 Head'].matrix).translation
        camera.location=center+Vector((0,-2,.04));aim(camera,center+Vector((0,0,.08)));camera.data.ortho_scale=.48
        scene.render.resolution_x=512;scene.render.resolution_y=512
        scene.render.filepath=str(review/f'face_{index}_030.png');bpy.ops.render.render(write_still=True)
    print('C010_PREVIEW='+json.dumps(dict(status='BAKED_AND_RENDERED_REVIEW',mapped_bones=len(mapping),frames=60,max_angle_error=max_angle_error)))


if __name__=='__main__':main()
