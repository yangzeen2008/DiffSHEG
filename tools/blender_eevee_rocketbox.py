"""Fast Blender 5.3 EEVEE Rocketbox dual-view renderer for 60-second comparisons.

Uses the exact same verified bone-retargeting, 51-channel ARKit shape-key binding,
camera framing, clay material, lighting, and readback error assertions as compare.py,
while rendering at 480x360 JPEG with BLENDER_EEVEE (~15x faster than Cycles).
"""

import json
import math
from pathlib import Path
import runpy
import sys
import time

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector


ROOT = Path("F:/study/DiffSHEG")
FACE_MAP = ROOT / "assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json"


def main(directory: Path):
    payload = json.loads((directory / "payload.json").read_text(encoding="utf-8"))
    transfer = runpy.run_path(str(ROOT / "assets/render_c010_unified_preview_v1.py"))
    mapping = transfer["bone_map"]()
    oriented_frame = transfer["oriented_frame"]

    rig = next(obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE")
    mesh = next(obj for obj in bpy.context.scene.objects if obj.type == "MESH" and obj.data.shape_keys)
    scene = bpy.context.scene
    rig.animation_data_clear()
    mesh.data.shape_keys.animation_data_clear()

    body_slot = next(slot for slot in mesh.material_slots if slot.material.name == "Clay_Hidden_Body")
    body = bpy.data.materials.new("C010ProbeOpaqueBody")
    body.use_nodes = True
    shader = body.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (0.34, 0.36, 0.39, 1)
    shader.inputs["Roughness"].default_value = 0.65
    body_slot.material = body

    channels = json.loads(FACE_MAP.read_text(encoding="utf-8"))["channels"]
    keys = mesh.data.shape_keys.key_blocks
    face_keys = [
        next(key for key in keys if key.name == ch["target"] or key.name.endswith("." + ch["target"]))
        for ch in channels
    ]
    assert len({key.name for key in face_keys}) == 51
    for key in keys:
        key.value = 0

    axis = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))
    bpy.context.view_layer.update()
    rig_inv = rig.matrix_world.inverted()
    bones = sorted(rig.pose.bones, key=lambda bone: len(bone.parent_recursive))
    rest = {bone.name: rig.matrix_world @ bone.bone.matrix_local for bone in bones}

    source = payload["source"]
    nodes = source["nodes"]
    index = {node["name"]: i for i, node in enumerate(nodes)}
    modeled = set(source["joint_nodes"])
    covered = set()
    align = {}
    for target, name in mapping.items():
        i = index[name]
        while i >= 0:
            covered.add(i)
            i = nodes[i]["parent"]
        bone = rig.data.bones[target]
        if target == "Bip01 Head":
            align[target] = Matrix.Identity(3)
            continue
        children = [child for child in bone.children if child.name in mapping]
        if target.endswith("Hand"):
            children = [rig.data.bones[target.replace("Hand", "Finger2")]]
        head, tail = (
            (bone.head_local, children[0].head_local)
            if children
            else (bone.parent.head_local, bone.head_local)
        )
        target_direction = rig.matrix_world.to_3x3() @ (tail - head)
        node = nodes[index[name]]
        child = next(child for child in nodes if child["parent"] == index[name])
        direction = axis @ Vector(child["offset"])
        if direction.length < 1e-5:
            direction = axis @ Vector(node["offset"])
        forward = Vector((0, -1, 0))
        align[target] = oriented_frame(direction, forward) @ oriented_frame(target_direction, forward).transposed()
    assert modeled <= covered

    camera = bpy.data.objects.new("C010BodyCamera", bpy.data.cameras.new("C010BodyCamera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.location = (0, -4, 1.15)
    camera.rotation_euler = (Vector((0, 0, 1.15)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2.35

    face_camera = bpy.data.objects.new("C010FaceCamera", bpy.data.cameras.new("C010FaceCamera"))
    scene.collection.objects.link(face_camera)
    face_camera.location = (0, -4, 1.56)
    face_camera.rotation_euler = camera.rotation_euler
    face_camera.data.type = "ORTHO"
    face_camera.data.ortho_scale = 0.68

    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 16
    scene.render.resolution_x, scene.render.resolution_y = 480, 360
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 92

    if scene.world is None:
        scene.world = bpy.data.worlds.new("C010World")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.40, 0.43, 0.48, 1)
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.7

    light = bpy.data.objects.new("C010Light", bpy.data.lights.new("C010Light", "AREA"))
    scene.collection.objects.link(light)
    light.location = (-1.7, -3, 3.2)
    light.rotation_euler = (Vector((0, 0, 1.25)) - light.location).to_track_quat("-Z", "Y").to_euler()
    light.data.energy = 350
    light.data.shape = "DISK"
    light.data.size = 3

    watched = [
        bone.name for bone in bones
        if bone.name in mapping and any(tok in bone.name for tok in ("Head", "Hand", "Forearm", "Finger"))
    ]

    poses = payload["poses"]
    n_total = len(poses)
    max_bone_err = 0.0
    max_face_err = 0.0
    min_margin = 1.0
    t0 = time.perf_counter()

    for idx_e, entry in enumerate(poses):
        v = entry["variant"]
        sf = int(entry["source_frame"])
        body_p = directory / f"{v}_body_{sf:04d}.jpg"
        face_p = directory / f"{v}_face_{sf:04d}.jpg"
        if body_p.exists() and face_p.exists():
            continue

        rotations = {}
        for i, rotvec in zip(source["joint_nodes"], entry["aa"]):
            vec = Vector(rotvec)
            rotations[i] = Quaternion(vec.normalized(), vec.length).to_matrix() if vec.length else Matrix.Identity(3)
        global_source = []
        for i, node in enumerate(nodes):
            rotation = rotations.get(i, Matrix.Identity(3))
            global_source.append(global_source[node["parent"]] @ rotation if node["parent"] >= 0 else rotation)

        assigned = {}
        expected = {}
        for bone in bones:
            name = bone.name
            if name in mapping:
                world_rotation = axis @ global_source[index[mapping[name]]] @ axis.transposed()
                rotation = world_rotation @ align[name] @ rest[name].to_quaternion().to_matrix()
                wanted = rotation.to_4x4()
                scale = rest[name].to_scale()
                wanted @= Matrix.Diagonal((*scale, 1))
                wanted.translation = (rig.matrix_world @ assigned[bone.parent.name]) @ (
                    rest[bone.parent.name].inverted() @ rest[name].translation
                )
                desired = rig_inv @ wanted
                expected[name] = rotation.to_quaternion()
            elif bone.parent is None or any(part in name for part in ("Thigh", "Calf", "Foot", "Toe")):
                desired = rig_inv @ rest[name]
            else:
                desired = None
            parent = (
                dict(parent_matrix=assigned[bone.parent.name], parent_matrix_local=bone.parent.bone.matrix_local)
                if bone.parent
                else {}
            )
            bone.matrix_basis = (
                bone.bone.convert_local_to_pose(desired, bone.bone.matrix_local, invert=True, **parent)
                if desired is not None
                else Matrix.Identity(4)
            )
            assigned[name] = bone.bone.convert_local_to_pose(bone.matrix_basis, bone.bone.matrix_local, **parent)

        face = [min(max(value, 0.0), 1.0) for value in entry["face"]]
        for key, value in zip(face_keys, face):
            key.value = value
        bpy.context.view_layer.update()

        pose_error = max(
            min(angle, 2 * math.pi - angle)
            for angle in (
                (rig.matrix_world @ rig.pose.bones[name].matrix).to_quaternion().rotation_difference(q).angle
                for name, q in expected.items()
            )
        )
        face_error = max(abs(key.value - value) for key, value in zip(face_keys, face))
        assert pose_error < 0.003 and face_error < 1e-6, f"err pose={pose_error} face={face_error}"
        max_bone_err = max(max_bone_err, pose_error)
        max_face_err = max(max_face_err, face_error)

        if idx_e % 30 == 0:
            obs = [world_to_camera_view(scene, camera, rig.matrix_world @ rig.pose.bones[name].tail) for name in watched]
            min_margin = min(min_margin, min(min(p.x, p.y, 1 - p.x, 1 - p.y) for p in obs))

        for view, out_p in ((camera, body_p), (face_camera, face_p)):
            scene.camera = view
            scene.render.filepath = str(out_p)
            bpy.ops.render.render(write_still=True)

        if (idx_e + 1) % 200 == 0 or idx_e == n_total - 1:
            el = time.perf_counter() - t0
            rate = (idx_e + 1) / max(el, 1e-3)
            eta = (n_total - idx_e - 1) / max(rate, 1e-3)
            print(f"[EEVEE] {payload.get('clip')} | {idx_e+1:4d}/{n_total} poses ({el:5.1f}s, ETA {eta:5.1f}s)", flush=True)

    summary = {
        "status": "EEVEE_COMPLETE",
        "blender": bpy.app.version_string,
        "clip": payload.get("clip"),
        "seed": payload.get("seed"),
        "n_poses": n_total,
        "max_bone_angle_error_rad": max_bone_err,
        "max_face_readback_error": max_face_err,
        "min_watched_bone_screen_margin": min_margin,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (directory / "verification_eevee.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"RESULT EEVEE complete: {summary}", flush=True)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1 :]
    main(Path(argv[0]).resolve())
