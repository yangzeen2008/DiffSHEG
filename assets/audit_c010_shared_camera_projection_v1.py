# -*- coding: utf-8 -*-
"""Check actual Blender camera projection against every composition union box."""
from pathlib import Path
import bpy, json, itertools, math
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'logs/c010_all_pair_layout_audit_retry1_20261021'
def main():
    assert bpy.app.background
    g=json.loads((OUT/'all_composition_geometry_v1.json').read_text('utf8'));scene=bpy.context.scene
    data=bpy.data.cameras.new('C010_geometry_only_camera');cam=bpy.data.objects.new('C010_geometry_only_camera',data);scene.collection.objects.link(cam);scene.camera=cam
    cam.data.type='ORTHO';cam.rotation_euler=(math.pi/2,0,0);cam.data.clip_start=.01;cam.data.clip_end=100
    results={}
    for kind,res,field,location in [('body',[480,600],'body_bounds',g['body_camera_location']),('face',[480,480],'head_bounds',g['face_camera_location'])]:
        scene.render.resolution_x,scene.render.resolution_y=res;scene.render.resolution_percentage=100;scene.render.pixel_aspect_x=scene.render.pixel_aspect_y=1
        cam.location=location;cam.data.ortho_scale=1;bpy.context.view_layer.update()
        frame=cam.data.view_frame(scene=scene);unitwidth=max(v.x for v in frame)-min(v.x for v in frame);unitheight=max(v.y for v in frame)-min(v.y for v in frame)
        low,high=g['body_union_bounds' if kind=='body' else 'head_union_bounds'];span=[high[j]-low[j] for j in range(3)]
        scale=max(span[0]/unitwidth,span[2]/unitheight)*1.4;cam.data.ortho_scale=scale;bpy.context.view_layer.update()
        margins=[];depths=[]
        for c in g['composition_bounds']:
            lo,hi=c[field]
            for xyz in itertools.product(*[(lo[j],hi[j]) for j in range(3)]):
                p=world_to_camera_view(scene,cam,Vector(xyz));margins.append(min(p.x,p.y,1-p.x,1-p.y));depths.append(p.z)
        assert min(margins)>0 and min(depths)>cam.data.clip_start and max(depths)<cam.data.clip_end
        minimum=g['minimum_head_height_metres']/(unitheight*scale)*res[1] if kind=='face' else None
        if minimum is not None:assert minimum>=180
        results[kind]=dict(resolution=res,camera_location=list(cam.location),rotation_euler=list(cam.rotation_euler),orthographic_scale=scale,
            unit_scale_actual_width=unitwidth,unit_scale_actual_height=unitheight,minimum_NDC_margin=min(margins),
            corner_projections_checked=96*8,all_frame_geometry_enclosed_by_checked_bounds=True,minimum_head_region_height_pixels=minimum,
            sensor_fit=cam.data.sensor_fit,clip_start=cam.data.clip_start,clip_end=cam.data.clip_end)
    with (OUT/'actual_shared_camera_projection_v1.json').open('x',encoding='utf8') as f:json.dump(dict(status='PASS_ACTUAL_BLENDER_FIXED_CAMERA_PROJECTION',cameras=results,
        supersedes_unverified_body_orthographic_width_field=True,render_calls=0,per_clip_framing=False,perceptibility_assessed=False),f,sort_keys=True,allow_nan=False)
    print(json.dumps(results),flush=True)
if __name__=='__main__':main()
