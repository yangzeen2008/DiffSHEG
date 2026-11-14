# -*- coding: utf-8 -*-
"""Reopen saved benchmark scene: poses, morphs, lights and image dependencies."""
from pathlib import Path
import bpy,json,hashlib
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/c010_shared_layout_benchmark_20261021'
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def main():
    assert bpy.app.background and bpy.app.version>=(5,2,0)
    p=read('logs/c010_unified_preview_20261021/render_payload_v1.json');original=read('logs/c010_unified_preview_20261021/retarget_and_display_receipt_v1.json');r=read('logs/c010_shared_layout_benchmark_20261021/render_receipt_v1.json')
    rigs=[bpy.data.objects['C010_'+v+'_rig'] for v in ('original','shuffled')];meshes=[bpy.data.objects['C010_'+v+'_avatar'] for v in ('original','shuffled')]
    channels=read('assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json')['channels'];max_pose=0;max_face=0
    assert all(len(rig.data.bones)==80 for rig in rigs) and all(len(m.data.vertices)==4734 for m in meshes)
    assert [s.material for s in meshes[0].material_slots]==[s.material for s in meshes[1].material_slots],'Identical shared materials'
    for frame in (1,30,60):
        bpy.context.scene.frame_set(frame);bpy.context.view_layer.update();raw=p['raw_face_coefficients'][frame-1];expected=[min(max(v,0),1) for v in raw]
        for j in (20,21):expected[j]=min(max(raw[j],0)*.25,.20)
        for vi,(rig,mesh) in enumerate(zip(rigs,meshes)):
            for name,pos in original['head_and_hand_motion'][frame-1]['avatars'][vi].items():max_pose=max(max_pose,((rig.matrix_world@rig.pose.bones[name].matrix).translation-Vector(pos)).length)
            keys=[next(k for k in mesh.data.shape_keys.key_blocks if k.name==c['target'] or k.name.endswith('.'+c['target'])) for c in channels]
            max_face=max(max_face,max(abs(k.value-v) for k,v in zip(keys,expected)))
    assert max_pose<1e-5 and max_face<1e-6
    lights=[o for o in bpy.context.scene.objects if o.type=='LIGHT' and not o.hide_render]
    assert [dict(name=o.name,matrix=[list(x) for x in o.matrix_world],energy=o.data.energy,size=o.data.size) for o in lights]==r['light_state']
    images=[]
    for image in bpy.data.images:
        if image.source!='FILE':continue
        if image.packed_file:images.append(dict(name=image.name,packed=True,packed_bytes=image.packed_file.size,sha256=hashlib.sha256(image.packed_file.data).hexdigest()))
        else:
            path=Path(bpy.path.abspath(image.filepath));assert path.is_file(),str(path)
            images.append(dict(name=image.name,packed=False,path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    receipt=dict(status='PASS_REOPENED_SHARED_LAYOUT_SCENE',rigs=2,bones_each=80,mesh_vertices_each=4734,frames_checked=[1,30,60],max_head_hand_error_metres=max_pose,max_face_value_error=max_face,
        shared_materials=True,lights_unchanged=True,image_dependencies=images,all_image_dependencies_packed=all(i['packed'] for i in images),render_calls=0)
    with (OUT/'saved_scene_readback_v1.json').open('x',encoding='utf8') as f:json.dump(receipt,f,sort_keys=True,allow_nan=False)
    print('RESULT '+json.dumps({k:v for k,v in receipt.items() if k!='image_dependencies'}),flush=True)
if __name__=='__main__':main()
