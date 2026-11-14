# -*- coding: utf-8 -*-
"""Fresh-process readback of the saved pair, then60 fixed CPU-rendered frames."""
from pathlib import Path
from mathutils import Vector
import bpy,json,time,math
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_unified_preview_20261021'
def main():
    start=time.monotonic()
    assert bpy.app.background and bpy.app.version>=(5,2,0)
    p=json.loads((OUT/'render_payload_v1.json').read_text('utf8'))
    receipt=json.loads((OUT/'retarget_and_display_receipt_v1.json').read_text('utf8'))
    mapping=json.loads((ROOT/'assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json').read_text('utf8'))['channels']
    rigs=[bpy.data.objects['C010_'+v+'_rig'] for v in ('original','shuffled')]
    meshes=[bpy.data.objects['C010_'+v+'_avatar'] for v in ('original','shuffled')]
    keys=[[next(k for k in m.data.shape_keys.key_blocks if k.name==r['target'] or k.name.endswith('.'+r['target'])) for r in mapping] for m in meshes]
    scene=bpy.context.scene;max_position_error=0;max_face_error=0;max_temporal_displacement=0;max_pair_hand_difference=0;previous=None
    for frame in range(60):
        scene.frame_set(frame+1);bpy.context.view_layer.update()
        raw=p['raw_face_coefficients'][frame];expected=[min(max(v,0),1) for v in raw]
        for j in (20,21):expected[j]=min(max(raw[j],0)*.25,.20)
        actuals=[]
        for vi,rig in enumerate(rigs):
            shift=Vector((-.85 if vi==0 else .85,0,0))
            max_face_error=max(max_face_error,max(abs(k.value-v) for k,v in zip(keys[vi],expected)))
            positions=[]
            for name,expected_position in receipt['head_and_hand_motion'][frame]['avatars'][vi].items():
                point=(rig.matrix_world@rig.pose.bones[name].matrix).translation-shift
                max_position_error=max(max_position_error,(point-Vector(expected_position)).length)
                positions.append(point)
            actuals.append(positions)
        if previous:
            max_temporal_displacement=max(max_temporal_displacement,max((a-b).length for aa,bb in zip(actuals,previous) for a,b in zip(aa,bb)))
        max_pair_hand_difference=max(max_pair_hand_difference,max((a-b).length for a,b in zip(actuals[0][1:],actuals[1][1:])))
        previous=actuals
    assert max_face_error<1e-6 and max_position_error<1e-5
    assert max_temporal_displacement>1e-5 and max_pair_hand_difference>1e-5
    # These are wiring checks only, not naturalness or coordination acceptance thresholds.
    report=dict(status='PASS_SAVED_SCENE_ALL60_FRAME_READBACK',frames=60,fps=15,
        max_face_value_error=max_face_error,max_head_hand_position_reload_error_m=max_position_error,
        max_head_hand_temporal_displacement_m=max_temporal_displacement,max_pair_hand_position_difference_m=max_pair_hand_difference,
        human_study_ready=False,scientific_quality_assessed=False,audio=False,new_model_calls=0,new_updates=0)
    with (OUT/'saved_scene_readback_v1.json').open('x',encoding='utf8') as f:json.dump(report,f,sort_keys=True)
    scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=4;scene.cycles.use_denoising=True
    scene.render.threads_mode='FIXED';scene.render.threads=4
    scene.render.resolution_x=960;scene.render.resolution_y=600;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB'
    frames=OUT/'video_frames';frames.mkdir()
    for frame in range(1,61):
        assert time.monotonic()-start<600 and not (OUT/'STOP.json').exists()
        scene.frame_set(frame);scene.render.filepath=str(frames/f'frame_{frame:03}.png');bpy.ops.render.render(write_still=True)
    report.update(status='COMPLETE_SILENT_DIAGNOSTIC_RENDER',elapsed_seconds=time.monotonic()-start,rendered_frames=60,
        resolution=[960,600],render_backend='Cycles CPU,4threads,4samples',trained_model_GPU_calls=0)
    with (OUT/'video_render_receipt_v1.json').open('x',encoding='utf8') as f:json.dump(report,f,sort_keys=True)
    print('C010_VIDEO='+json.dumps(report))
if __name__=='__main__':main()
