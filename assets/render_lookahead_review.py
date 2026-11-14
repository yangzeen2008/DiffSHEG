"""Headless Blender bone-mesh preview; never touches an open Blender session."""

import argparse
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--preview-only', action='store_true')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    # Blender resolves render output paths differently from Python's cwd.
    args.case = args.case.resolve()
    data = json.loads((args.case / 'metadata.json').read_text())
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.render.resolution_x, scene.render.resolution_y = 1600, 900
    scene.render.resolution_percentage = 100
    scene.render.fps = 15
    shading = scene.display.shading
    shading.light, shading.color_type = 'STUDIO', 'OBJECT'
    shading.show_shadows = True
    shading.show_cavity = True
    shading.background_type = 'WORLD'
    scene.world.color = (0.025, 0.025, 0.03)
    colors = [(1, .42, .1, 1), (.12, .5, 1, 1), (.7, .3, .9, 1), (.12, .8, .45, 1)]
    armatures = []
    for index, label in enumerate(data['labels']):
        bpy.ops.import_anim.bvh(filepath=str(args.case / f'variant_{index}.bvh'))
        arm = bpy.context.object
        arm.name = label
        armatures.append(arm)
        for bone in arm.pose.bones:
            length = bone.bone.length
            if length < .001:
                continue
            # A tapered solid bone shows forearm twist better than a line.
            radius = min(2.2, max(.25, length * .09))
            bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=radius,
                                           radius2=radius * .3, depth=length)
            obj = bpy.context.object
            obj.name = f'{label}_{bone.name}'
            for vertex in obj.data.vertices:
                x, y, z = vertex.co
                vertex.co = (x, z + length / 2, -y)
            obj.color = colors[index]
            constraint = obj.constraints.new('COPY_TRANSFORMS')
            constraint.target, constraint.subtarget = arm, bone.name
    scene.frame_set(1)
    bpy.context.view_layer.update()
    all_points = [arm.matrix_world @ bone.head for arm in armatures for bone in arm.pose.bones]
    min_z = min(p.z for p in all_points)
    max_z = max(p.z for p in all_points)
    center_x = (min(p.x for p in all_points) + max(p.x for p in all_points)) / 2
    bpy.ops.mesh.primitive_plane_add(size=1000, location=(center_x, 0, min_z - 1))
    bpy.context.object.color = (.06, .065, .075, 1)
    target = Vector((center_x, 0, (min_z + max_z) / 2))
    bpy.ops.object.camera_add(location=(center_x, -700, target.z + 25))
    camera = bpy.context.object
    camera.rotation_euler = (target - camera.location).to_track_quat('-Z', 'Y').to_euler()
    camera.data.type, camera.data.ortho_scale = 'ORTHO', 485
    scene.camera = camera
    scene.render.image_settings.file_format = 'PNG'
    scene.frame_start, scene.frame_end = 1, data['frames']
    if args.preview_only:
        for frame in (1, 35, 150):
            scene.frame_set(frame)
            scene.render.filepath = str(args.case / f'preview_{frame:04d}.png')
            bpy.ops.render.render(write_still=True)
    else:
        scene.render.filepath = str(args.case / 'frames/frame_')
        (args.case / 'frames').mkdir(exist_ok=True)
        bpy.ops.render.render(animation=True)


if __name__ == '__main__':
    main()
