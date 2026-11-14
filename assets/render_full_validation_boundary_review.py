"""Render full-speed and slow boundary comparison videos."""

from __future__ import annotations

import json
import math
import os
import pathlib
import shutil
import subprocess
import tempfile

import bpy


ROOT = pathlib.Path(r"F:\study\DiffSHEG")
REVIEW_ROOT = ROOT / "bvh_output" / "final_boundary_review"
FFMPEG = pathlib.Path(
    r"C:\Users\yangz\AppData\Local\Microsoft\WinGet\Packages"
    r"\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
    r"\ffmpeg-8.1-full_build\bin\ffmpeg.exe"
)
FPS = 15
SPACING = 115.0
BLIND_RENDER = os.environ.get("DIFFSHEG_RENDER_BLIND") == "1"
REPAIR_RENDER = os.environ.get("DIFFSHEG_RENDER_REPAIR") == "1"
ROOT_RENDER = os.environ.get("DIFFSHEG_RENDER_ROOT") == "1"
DIAGNOSTIC_ONLY = os.environ.get("DIFFSHEG_DIAGNOSTIC_ONLY") == "1"
CASE_FILTER = os.environ.get("DIFFSHEG_CASE_FILTER")
VARIANTS = (
    ("GROUND TRUTH", "ground_truth.bvh", "THEME09", (1.0, 0.32, 0.06, 1.0)),
    ("BLEND 5", "blend5.bvh", "THEME01", (0.08, 0.48, 1.0, 1.0)),
    ("BLEND 7", "blend7.bvh", "THEME04", (0.35, 0.85, 0.30, 1.0)),
)


def clear_scene_assets() -> None:
    for obj in list(bpy.data.objects):
        if obj.type in {"ARMATURE", "MESH", "FONT", "CURVE"}:
            bpy.data.objects.remove(obj, do_unlink=True)
    for action in list(bpy.data.actions):
        bpy.data.actions.remove(action)


def offset_bvh(source: pathlib.Path, x_offset: float, destination: pathlib.Path) -> None:
    lines = source.read_text(encoding="utf-8").splitlines(keepends=True)
    motion_index = next(i for i, line in enumerate(lines) if line.strip() == "MOTION")
    data_start = motion_index + 3
    output = lines[:data_start]
    for line in lines[data_start:]:
        values = line.strip().split()
        if len(values) >= 6:
            values[0] = f"{float(values[0]) + x_offset:.6f}"
            output.append(" ".join(values) + "\n")
    destination.write_text("".join(output), encoding="utf-8", newline="\n")


def import_colored(path: pathlib.Path, name: str, palette: str, color: tuple[float, ...]):
    bpy.ops.import_anim.bvh(filepath=str(path))
    armature = bpy.context.object
    armature.name = name
    armature.show_in_front = True
    armature.color = color
    armature.data.show_bone_colors = True
    for bone in armature.pose.bones:
        bone.color.palette = palette
    return armature


def add_label(text: str, x_position: float, color: tuple[float, ...]) -> None:
    bpy.ops.object.text_add(location=(x_position, 0, -22))
    label = bpy.context.object
    label.data.body = text
    label.data.size = 7
    label.data.align_x = "CENTER"
    label.rotation_euler = (math.radians(90), 0, 0)
    label.color = color


def add_ground_reference(armatures) -> None:
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    minimum_z = min(
        min((armature.matrix_world @ bone.head).z, (armature.matrix_world @ bone.tail).z)
        for armature in armatures
        for bone in armature.pose.bones
    )
    curve = bpy.data.curves.new("GroundReference", type="CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.35
    curve.bevel_resolution = 0
    spline = curve.splines.new("POLY")
    spline.points.add(1)
    spline.points[0].co = (-230.0, 0.0, minimum_z, 1.0)
    spline.points[1].co = (230.0, 0.0, minimum_z, 1.0)
    ground = bpy.data.objects.new("GroundReference", curve)
    ground.color = (0.32, 0.32, 0.32, 1.0)
    bpy.context.scene.collection.objects.link(ground)


def frame_view(armatures):
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    for armature in armatures:
        armature.select_set(True)
    bpy.context.view_layer.objects.active = armatures[0]
    area = next(area for area in bpy.context.screen.areas if area.type == "VIEW_3D")
    region = next(region for region in area.regions if region.type == "WINDOW")
    with bpy.context.temp_override(area=area, region=region):
        bpy.ops.view3d.view_axis(type="FRONT", align_active=False)
        bpy.ops.view3d.view_selected(use_all_regions=False)
    area.spaces[0].region_3d.view_distance *= 0.52
    return area


def encode_frames(
    frame_dir: pathlib.Path,
    start_frame: int,
    framerate: str,
    output: pathlib.Path,
    title: str,
    panel_labels: tuple[str, str, str],
    audio: pathlib.Path | None = None,
) -> None:
    command = [
        str(FFMPEG), "-y", "-framerate", framerate,
        "-start_number", str(start_frame),
        "-i", str(frame_dir / "frame_%04d.png"),
    ]
    if audio is not None:
        command += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0"]
    video_filter = (
        "drawbox=x=0:y=0:w=iw:h=70:color=black@0.62:t=fill,"
        "drawbox=x=0:y=982:w=iw:h=98:color=black@0.75:t=fill,"
        f"drawtext=fontfile='C\\:/Windows/Fonts/arialbd.ttf':text='{title}':"
        "fontcolor=white:fontsize=30:x=(w-text_w)/2:y=19,"
        f"drawtext=fontfile='C\\:/Windows/Fonts/arialbd.ttf':text='{panel_labels[0]}':"
        "fontcolor=white:fontsize=30:x=650-text_w/2:y=1012,"
        f"drawtext=fontfile='C\\:/Windows/Fonts/arialbd.ttf':text='{panel_labels[1]}':"
        "fontcolor=white:fontsize=30:x=960-text_w/2:y=1012,"
        f"drawtext=fontfile='C\\:/Windows/Fonts/arialbd.ttf':text='{panel_labels[2]}':"
        "fontcolor=white:fontsize=30:x=1270-text_w/2:y=1012"
    )
    command += [
        "-vf", video_filter, "-r", "30", "-c:v", "libx264",
        "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
    ]
    if audio is not None:
        command += ["-c:a", "aac", "-shortest"]
    command.append(str(output))
    subprocess.run(command, check=True)


def render_case(case_dir: pathlib.Path) -> None:
    metadata = json.loads((case_dir / "metadata.json").read_text(encoding="utf-8"))
    window_index = int(metadata["output_window_index"])
    boundary_frame = int(metadata["boundary_frame_zero_based"])
    frame_count = int(metadata["frame_count"])
    variants = VARIANTS
    if ROOT_RENDER:
        variants = (
            VARIANTS[0],
            ("RAW BLEND 7", "blend7.bvh", "THEME01", (0.08, 0.48, 1.0, 1.0)),
            ("FULL-FREE RELEASE", "blend7_full_free.bvh", "THEME04", (0.35, 0.85, 0.30, 1.0)),
        )
    elif REPAIR_RENDER:
        variants = (
            VARIANTS[0],
            ("RAW BLEND 7", "blend7.bvh", "THEME01", (0.08, 0.48, 1.0, 1.0)),
            ("REPAIRED BLEND 7", "blend7_repaired.bvh", "THEME04", (0.35, 0.85, 0.30, 1.0)),
        )
    elif BLIND_RENDER:
        answers = json.loads(
            (REVIEW_ROOT / "blind_review_answers.json").read_text(encoding="utf-8")
        )
        answer = next(
            item for item in answers["cases"] if item["window_index"] == window_index
        )
        source_by_name = {"blend5": "blend5.bvh", "blend7": "blend7.bvh"}
        candidate_color = (0.08, 0.48, 1.0, 1.0)
        variants = (
            VARIANTS[0],
            ("CANDIDATE A", source_by_name[answer["candidate_a"]], "THEME01", candidate_color),
            ("CANDIDATE B", source_by_name[answer["candidate_b"]], "THEME01", candidate_color),
        )
    required = [case_dir / filename for _, filename, _, _ in variants]
    required += [case_dir / "audio.wav", FFMPEG]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    clear_scene_assets()
    temporary = pathlib.Path(tempfile.mkdtemp(prefix=f"diffsheg_fullval_{window_index}_"))
    try:
        armatures = []
        for index, (label, filename, palette, color) in enumerate(variants):
            x_position = (index - 1) * SPACING
            shifted = temporary / f"variant_{index}.bvh"
            offset_bvh(case_dir / filename, x_position, shifted)
            armatures.append(import_colored(shifted, label, palette, color))

        add_ground_reference(armatures)

        area = frame_view(armatures)
        shading = area.spaces[0].shading
        shading.type = "SOLID"
        shading.color_type = "OBJECT"
        shading.light = "STUDIO"
        overlay = area.spaces[0].overlay
        overlay.show_floor = False
        overlay.show_axis_x = False
        overlay.show_axis_y = False
        overlay.show_axis_z = False
        overlay.show_cursor = False
        # Blender 5.2 makes file_format depend on the new media_type selector.
        # The template is saved as video output, so switch back to image output
        # before selecting PNG for the OpenGL frame sequence.
        scene.render.image_settings.media_type = "IMAGE"
        scene.render.image_settings.file_format = "PNG"

        if DIAGNOSTIC_ONLY:
            diagnostic_dir = case_dir / "corrected_export_diagnostic"
            diagnostic_dir.mkdir(exist_ok=True)
            region = next(region for region in area.regions if region.type == "WINDOW")
            diagnostic_frames = sorted(
                {1, min(frame_count, 45), boundary_frame + 1, min(frame_count, 120)}
            )
            with bpy.context.temp_override(area=area, region=region):
                for frame_number in diagnostic_frames:
                    scene.frame_set(frame_number)
                    scene.render.filepath = str(
                        diagnostic_dir / f"frame_{frame_number:04d}.png"
                    )
                    bpy.ops.render.opengl(write_still=True, view_context=True)
            print(f"DIAGNOSTIC_DIR={diagnostic_dir}")
            return

        full_frames = temporary / "full_frames"
        full_frames.mkdir()
        scene.render.filepath = str(full_frames / "frame_")
        scene.frame_start = 1
        scene.frame_end = frame_count
        region = next(region for region in area.regions if region.type == "WINDOW")
        with bpy.context.temp_override(area=area, region=region):
            bpy.ops.render.opengl(animation=True, view_context=True)
        panel_labels = tuple(item[0] for item in variants)
        if ROOT_RENDER:
            full_output = case_dir / "root_gt_raw_fullfree_fullspeed.mp4"
        elif REPAIR_RENDER:
            full_output = case_dir / "repair_gt_raw_repaired_fullspeed.mp4"
        elif BLIND_RENDER:
            full_output = case_dir / "blind_gt_a_b_fullspeed.mp4"
        else:
            full_output = case_dir / "gt_blend5_blend7_fullspeed.mp4"
        encode_frames(
            full_frames,
            1,
            "15",
            full_output,
            (
                f"ROOT RELEASE WINDOW {window_index} | REAL TIME"
                if ROOT_RENDER
                else (
                    f"ROTATION REPAIR WINDOW {window_index} | REAL TIME"
                    if REPAIR_RENDER
                    else (
                        f"BLIND REVIEW WINDOW {window_index} | REAL TIME"
                        if BLIND_RENDER
                        else f"FULL VALIDATION WINDOW {window_index} | REAL TIME"
                    )
                )
            ),
            panel_labels,
            case_dir / "audio.wav",
        )

        slow_frames = temporary / "slow_frames"
        slow_frames.mkdir()
        slow_start_zero = max(0, boundary_frame - 18)
        slow_end_zero = min(frame_count - 1, boundary_frame + 24)
        scene.render.filepath = str(slow_frames / "frame_")
        scene.frame_start = slow_start_zero + 1
        scene.frame_end = slow_end_zero + 1
        with bpy.context.temp_override(area=area, region=region):
            bpy.ops.render.opengl(animation=True, view_context=True)
        if ROOT_RENDER:
            slow_output = case_dir / "root_gt_raw_fullfree_boundary_slow4x.mp4"
        elif REPAIR_RENDER:
            slow_output = case_dir / "repair_gt_raw_repaired_boundary_slow4x.mp4"
        elif BLIND_RENDER:
            slow_output = case_dir / "blind_gt_a_b_boundary_slow4x.mp4"
        else:
            slow_output = case_dir / "gt_blend5_blend7_boundary_slow4x.mp4"
        encode_frames(
            slow_frames,
            scene.frame_start,
            "3.75",
            slow_output,
            (
                f"ROOT RELEASE WINDOW {window_index} | 4X SLOW"
                if ROOT_RENDER
                else (
                    f"ROTATION REPAIR WINDOW {window_index} | 4X SLOW"
                    if REPAIR_RENDER
                    else (
                        f"BLIND REVIEW WINDOW {window_index} | 4X SLOW"
                        if BLIND_RENDER
                        else f"WINDOW {window_index} | 4X SLOW | BOUNDARY AT CENTER"
                    )
                )
            ),
            panel_labels,
        )
        print(f"REVIEW_FULL={full_output}")
        print(f"REVIEW_SLOW={slow_output}")
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


case_paths = sorted(path for path in REVIEW_ROOT.glob("window_*") if path.is_dir())
if CASE_FILTER:
    case_paths = [path for path in case_paths if path.name == CASE_FILTER]
for case_path in case_paths:
    render_case(case_path)

if os.environ.get("QUIT_AFTER_RENDER") == "1":
    bpy.ops.wm.quit_blender()
