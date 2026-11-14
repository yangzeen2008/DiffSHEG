# -*- coding: utf-8 -*-
"""Headless, read-only Rocketbox rig audit. Run only in factory Blender."""
import bpy
import json
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    out = root/'logs/c010_unified_preview_20261021'
    assert bpy.app.background and bpy.app.version >= (5, 2, 0)
    mapping = json.loads((root/'assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json').read_text('utf8'))
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    rigs = [o for o in bpy.data.objects if o.type == 'ARMATURE']
    report = dict(version=bpy.app.version_string, blend=bpy.data.filepath,
        armatures=[dict(name=o.name, matrix_world=[list(r) for r in o.matrix_world],
            bones=[dict(name=b.name,parent=b.parent.name if b.parent else None,
                head=list(b.head_local),tail=list(b.tail_local),matrix=[list(r) for r in b.matrix_local]) for b in o.data.bones],
            constraints=[dict(bone=b.name,type=c.type) for b in o.pose.bones for c in b.constraints]) for o in rigs],
        meshes=[dict(name=o.name,vertices=len(o.data.vertices),polygons=len(o.data.polygons),
            matrix_world=[list(r) for r in o.matrix_world],materials=[s.material.name if s.material else None for s in o.material_slots],
            modifiers=[dict(type=m.type,object=getattr(m,'object',None).name if getattr(m,'object',None) else None) for m in o.modifiers],
            shape_keys=[k.name for k in o.data.shape_keys.key_blocks] if o.data.shape_keys else [],
            groups=[g.name for g in o.vertex_groups]) for o in meshes])
    face = [o for o in meshes if o.data.shape_keys]
    assert len(face)==1 and len(rigs)==1
    keys=face[0].data.shape_keys.key_blocks
    targets={c['target']:next((k.name for k in keys if k.name==c['target'] or k.name.endswith('.'+c['target'])),None) for c in mapping['channels']}
    assert all(targets.values()) and len(targets)==51
    report.update(mapped_face_keys=targets,actual_shape_keys_verified=True,
        body_deformation_not_yet_verified=True,new_model_calls=0,new_updates=0)
    with (out/'actual_rig_audit_v1.json').open('x',encoding='utf8') as f:json.dump(report,f,ensure_ascii=False,sort_keys=True)
    print('C010_RIG_AUDIT='+json.dumps(dict(version=report['version'],bones=len(rigs[0].data.bones),mapped=51)))


if __name__=='__main__':main()
