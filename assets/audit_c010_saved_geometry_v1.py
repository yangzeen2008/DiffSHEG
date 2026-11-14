# -*- coding: utf-8 -*-
"""Fresh saved-scene limb direction/length and static lower-body checks."""
from pathlib import Path
from mathutils import Quaternion,Matrix,Vector
import bpy,json,math,time
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_unified_preview_20261021'
def main():
    start=time.monotonic();scene=bpy.context.scene
    payload=json.loads((OUT/'render_payload_v1.json').read_text('utf8'))
    receipt=json.loads((OUT/'retarget_and_display_receipt_v1.json').read_text('utf8'))
    mapping=receipt['mapping'];nodes=payload['source_nodes'];source_ids={n['name']:i for i,n in enumerate(nodes)}
    C=Matrix(((1,0,0),(0,0,-1),(0,1,0)))
    lengths={};max_direction_error=0;max_head_error=0;max_static_error=0
    for vi,v in enumerate(payload['variants']):
        rig=bpy.data.objects['C010_'+v['id']+'_rig']
        frozen={b.name:rig.matrix_world@b.bone.matrix_local for b in rig.pose.bones if any(s in b.name for s in ('Thigh','Calf','Foot','Toe'))}
        for frame in range(60):
            assert time.monotonic()-start<60
            scene.frame_set(frame+1);bpy.context.view_layer.update()
            for target,source in mapping.items():
                bone=rig.pose.bones[target]
                children=[c for c in bone.children if c.name in mapping]
                if target.endswith('Hand'):children=[rig.pose.bones[target.replace('Hand','Finger2')]]
                if children:
                    actual=(rig.matrix_world@children[0].matrix).translation-(rig.matrix_world@bone.matrix).translation
                    key=(vi,target);lengths.setdefault(key,[]).append(actual.length)
                    src=source_ids[source];child=next(n for n in nodes if n['parent']==src)
                    direction=Quaternion(v['source_global_rotation_quaternions_wxyz'][frame][src])@(C@Vector(child['offset']))
                    max_direction_error=max(max_direction_error,actual.angle(direction))
            head=rig.pose.bones['Bip01 Head']
            actual_delta=(rig.matrix_world@head.matrix).to_quaternion()@(rig.matrix_world@head.bone.matrix_local).to_quaternion().inverted()
            expected=Quaternion(v['source_global_rotation_quaternions_wxyz'][frame][source_ids['Head']])
            angle=actual_delta.rotation_difference(expected).angle
            max_head_error=max(max_head_error,min(angle,2*math.pi-angle))
            for name,rest in frozen.items():max_static_error=max(max_static_error,((rig.matrix_world@rig.pose.bones[name].matrix).translation-rest.translation).length)
    max_length_drift=max(max(v)-min(v) for v in lengths.values())
    assert max_direction_error<.002 and max_head_error<.002 and max_length_drift<1e-5 and max_static_error<1e-5
    report=dict(status='PASS_SAVED_RETARGET_DIRECTION_LENGTH_AND_HEAD_SOURCE',frames_per_composition=60,
        measured_edges=len(lengths),max_limb_direction_error_radians=max_direction_error,
        max_head_source_rotation_error_radians=max_head_error,max_segment_length_drift_m=max_length_drift,
        max_static_lower_body_position_error_m=max_static_error,quality_or_coherence_assessed=False,
        angular_tolerance_radians=.002,length_tolerance_m=1e-5,tolerances_are_numerical_wiring_only=True,
        retarget_position_equivalence_not_claimed=True,new_model_calls=0,new_updates=0)
    with (OUT/'saved_geometry_readback_v1.json').open('x',encoding='utf8') as f:json.dump(report,f,sort_keys=True)
    print('C010_GEOMETRY='+json.dumps(report))
if __name__=='__main__':main()
