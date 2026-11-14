# -*- coding: utf-8 -*-
"""One fixed original/swapped CPU character render; no model generation."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import time

import numpy as np
import psutil

ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_E9_Wayne22_E2_pair_preview_20261021'
OUT=ROOT/NS
SCOPE='logs/c010_E9_Wayne22_pair_preview_20261021/next_Wayne22_E2_reverse_anchor_plan_v1.json'
SCRIPT='assets/render_c010_E9_Wayne22_E2_pair_preview_v1.py'
ENCODER='assets/encode_c010_E9_Wayne22_E2_pair_preview_v1.py'
BLENDER=Path('F:/steam/steamapps/common/Blender/blender.exe')


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    path=Path(p)
    if not path.is_absolute():path=ROOT/path
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())


def check(b):assert bind(b['path'])==b,b['path']


def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists()
    assert psutil.virtual_memory().available>6<<30 and psutil.disk_usage(str(ROOT)).free>2<<30
    assert not any((p.info['name'] or '').lower()=='blender.exe' for p in psutil.process_iter(['name']))
    assert shutil.which('ffmpeg') and shutil.which('ffprobe')
    scope=read(SCOPE)
    assert scope['clip']=='1_wayne_0_22_22' and scope['source']['source_index']==0
    assert (scope['frames'],scope['fps'],scope['duration_seconds'])==(60,15,4)
    assert scope['A']['condition']=='swapped' and scope['B']['condition']=='original'
    assert scope['A']['expression_seed']==scope['B']['expression_seed']==244123
    assert [scope[s]['gesture_seed'] for s in ('A','B')]==[144123,244123]
    previous=read('logs/c010_E9_display_transfer_20261021/current_handoff_and_result_v1.json')
    authority=read('logs/c010_E9_Wayne22_pair_preview_20261021/delivery_verification_v1.json');assert authority['reverse_anchor_input_plan_binding']==bind(SCOPE)
    for key in ('geometry_binding','result_binding','independent_verification_binding'):check(previous[key])
    geometry=read(previous['geometry_binding']['path'])
    assert geometry['status']=='COMPLETE_ACTUAL_GEOMETRY_NO_RENDER'
    assert geometry['all_body_camera_margin_above_005'] and geometry['all_face_camera_margin_above_005']
    for key in ('payload_binding','PCM_binding','scene_binding','camera_binding','channel_binding','mapping_helper_binding'):check(scope[key])
    with np.load(ROOT/scope['payload_binding']['path'],allow_pickle=False) as z:
        assert z['quaternions'].shape==(2,60,88,4) and z['raw_faces'].shape==(2,60,51)
        assert np.array_equal(z['raw_faces'][0],z['raw_faces'][1])
        assert np.array_equal(z['display_faces'][0],z['display_faces'][1])
        assert not np.array_equal(z['quaternions'][0],z['quaternions'][1])
    textures=read('logs/c010_shared_layout_benchmark_20261021/external_image_dependency_readback_v1.json')['bindings']
    inputs=[bind(p) for p in ('assets/run_c010_E9_Wayne22_E2_pair_preview_v1.py',SCRIPT,ENCODER,SCOPE,str(BLENDER),
        'assets/render_c010_unified_preview_v1.py','assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json')]
    inputs+=[scope[key] for key in ('payload_binding','PCM_binding','scene_binding','camera_binding','channel_binding','mapping_helper_binding')]
    inputs+=[previous[key] for key in ('geometry_binding','result_binding','independent_verification_binding')]+textures
    inputs += [bind('logs/c010_E9_Wayne22_pair_preview_20261021/delivery_verification_v1.json'),bind('logs/c010_E9_Wayne22_pair_preview_20261021/render_plan_v1.json')]
    for b in inputs:check(b)
    OUT.mkdir()
    save('render_plan_v1.json',dict(status='ONE_CPU_FIXED_WAYNE22_E2_SWAPPED_ORIGINAL_DIAGNOSTIC',
        clip=scope['clip'],source=scope['source'],trial_id=scope['trial_id'],A=scope['A'],B=scope['B'],
        frames=60,fps=15,input_bindings=inputs,external_texture_bindings=textures,
        payload_binding=scope['payload_binding'],scene_binding=scope['scene_binding'],
        camera_binding=scope['camera_binding'],PCM_binding=scope['PCM_binding'],display_transfer=scope['display_transfer'],
        CPU_render_seconds=1050,RSS_limit_bytes=3<<30,CPU_threads=4,
        shared_lights=True,shared_material=True,same_raw_expression_anchor=True,
        new_model_calls=0,new_updates=0,ratings=0,human_study_ready=False))
    began=time.monotonic();peak=0;reason=None;last_report=-30
    with (OUT/'CPU_render_stdout_v1.txt').open('xb') as log:
        child=subprocess.Popen([str(BLENDER),'--background','--factory-startup','--disable-autoexec',
            str(ROOT/scope['scene_binding']['path']),'--python-exit-code','1','--python',str(ROOT/SCRIPT)],
            cwd=str(ROOT),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4'),stdout=log,stderr=subprocess.STDOUT)
        process=psutil.Process(child.pid);birth=process.create_time()
        save('owned_process_start_v1.json',dict(pid=child.pid,birth=birth,parent_pid=os.getpid(),CPU_render_seconds=1050,RSS_limit_bytes=3<<30))
        try:
            while child.poll() is None:
                try:peak=max(peak,process.memory_info().rss)
                except psutil.NoSuchProcess:pass
                elapsed=time.monotonic()-began
                if elapsed>1050:reason='1050-second render cap'
                if peak>3<<30:reason='3GiB RSS cap'
                if (OUT/'STOP.json').exists():reason='STOP'
                if reason:child.kill();break
                if elapsed-last_report>=30:
                    progress=read(NS+'/progress.json') if (OUT/'progress.json').exists() else dict(completed_frames=0,rendered_images=0)
                    print(json.dumps(dict(progress,phase='CPU Wayne22 E2 pair',controller_elapsed_seconds=round(elapsed,1),peak_RSS_MiB=round(peak/2**20,1))),flush=True)
                    last_report=elapsed
                time.sleep(.5)
            code=child.wait(timeout=15)
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    for b in inputs:check(b)
    save('CPU_process_exit_v1.json',dict(returncode=code,stop_reason=reason,pid=child.pid,birth=birth,
        elapsed_seconds=time.monotonic()-began,peak_RSS_bytes=peak,process_exited_and_reaped=True,
        all_inputs_unchanged=True,new_model_calls=0,new_updates=0))
    print('RESULT '+json.dumps(dict(status='CPU_WAYNE22_E2_PAIR_RENDER_EXIT',returncode=code,seconds=time.monotonic()-began,peak_RSS_MiB=peak/2**20)),flush=True)
    assert code==0 and reason is None,'See owned CPU render log.'


if __name__=='__main__':main()
