# -*- coding: utf-8 -*-
"""One bounded CPU face-render phase, protecting all prior evidence."""
from pathlib import Path
import hashlib,json,os,subprocess,time
import psutil
ROOT=Path(__file__).resolve().parents[1]
NS='logs/c010_dynamic_face_visibility_retry1_20261021';OUT=ROOT/NS
PREVIEW='logs/c010_unified_preview_20261021'
AUDIO='logs/c010_fixed_pair_audio_alignment_20261021'
SELF='assets/run_c010_dynamic_face_visibility_v2.py'
SCRIPT='assets/render_c010_dynamic_face_visibility_v2.py'
BLENDER=Path('F:/steam/steamapps/common/Blender/blender.exe')
def bind(path):
    p=Path(path);p=p if p.is_absolute() else ROOT/p;h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return dict(path=path,bytes=p.stat().st_size,sha256=h.hexdigest())
def read(path):return json.loads((ROOT/path).read_text('utf8'))
def check(b):assert bind(b['path'])==b,b['path']
def save(name,obj):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,sort_keys=True,allow_nan=False)
def main():
    assert not OUT.exists(),'Exclusive new render phase'
    assert psutil.virtual_memory().available>6<<30,'Need6GiB available'
    assert not any(p.info['name'].lower()=='blender.exe' for p in psutil.process_iter(['name']) if p.info['name']),'One Blender only'
    old=read(PREVIEW+'/current_handoff_and_result_v1.json');audio=read(AUDIO+'/current_handoff_and_result_v2.json')
    assert old['source']=='1_wayne_0_111_111' and old['recipe']=='x0' and old['frames']==60 and audio['motion_audio_source_correspondence_verified']
    inputs=[old[k] for k in ('scene_binding','payload_binding','geometry_binding')]+[audio[k] for k in ('PCM_binding','alignment_binding','video_binding')]
    inputs+=[bind(p) for p in (SELF,SCRIPT,PREVIEW+'/retarget_and_display_receipt_v1.json',PREVIEW+'/video_encoding_and_decode_v1.json',
        'assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json',str(BLENDER))]
    for b in inputs:check(b)
    OUT.mkdir();save('render_plan_v1.json',dict(status='ONE_FIXED_PAIR_DYNAMIC_FACE_ONLY',input_bindings=inputs,
        frames=60,fps=15,variants=['original','shuffled'],source_animation_binding=old['scene_binding'],
        audio_binding=audio['PCM_binding'],CPU_seconds=900,RSS_limit_bytes=4<<30,renderer='Cycles CPU,4threads,8samples',
        no_model_generation=True,no_new_training=True,no_48_trial_expansion=True,no_ratings=True,
        visibility_threshold_role='Engineering footprint180pixels, never human perceptibility or scientific acceptance'))
    start=time.monotonic();peak=0;reason=None
    command=[str(BLENDER),'--background','--factory-startup','--disable-autoexec',str(ROOT/old['scene_binding']['path']),
        '--python-exit-code','1','--python',str(ROOT/SCRIPT)]
    with (OUT/'CPU_render_stdout_v1.txt').open('xb') as log:
        child=subprocess.Popen(command,cwd=str(ROOT),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4'),stdout=log,stderr=subprocess.STDOUT)
        process=psutil.Process(child.pid);birth=process.create_time()
        try:
            while child.poll() is None:
                try:peak=max(peak,process.memory_info().rss)
                except psutil.NoSuchProcess:pass
                if time.monotonic()-start>900:reason='900-second deadline'
                if peak>4<<30:reason='4GiB RSS cap'
                if (OUT/'STOP.json').exists():reason='STOP'
                if reason:child.kill();break
                time.sleep(.5)
            code=child.wait(timeout=15)
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    for b in inputs:check(b)
    save('CPU_process_exit_v1.json',dict(returncode=code,stop_reason=reason,pid=child.pid,birth=birth,CPU_peak_RSS_bytes=peak,
        elapsed_seconds=time.monotonic()-start,process_exited_and_reaped=True,all_bound_inputs_unchanged=True,
        new_model_calls=0,new_updates=0,render_backend='Cycles CPU'))
    print(json.dumps(dict(returncode=code,stop_reason=reason,elapsed_seconds=time.monotonic()-start,peak_RSS_bytes=peak)))
    assert code==0 and reason is None,'Face render failed; see own stdout'
if __name__=='__main__':main()
