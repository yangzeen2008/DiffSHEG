# -*- coding: utf-8 -*-
"""Prepare and run only first original trial, with external textures frozen."""
from pathlib import Path
import hashlib,json,os,subprocess,time
import psutil
ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_first_manifest_trial_20261021';OUT=ROOT/NS
OLD='logs/c010_all_pair_layout_audit_retry1_20261021';AUDIO='logs/c010_remaining_sources_audio_20261021'
SELF='assets/run_c010_first_manifest_trial_v1.py';SCRIPT='assets/render_c010_first_manifest_trial_v1.py';BLENDER=Path('F:/steam/steamapps/common/Blender/blender.exe')
def read(p):return json.loads((ROOT/p).read_text('utf8'))
def bind(p):
    path=Path(p);path=path if path.is_absolute() else ROOT/path;h=hashlib.sha256()
    with path.open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())
def check(b):assert bind(b['path'])==b,b['path']
def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,sort_keys=True,allow_nan=False)
def main():
    assert not OUT.exists(),'Exclusive namespace';assert psutil.virtual_memory().available>6<<30 and psutil.disk_usage(str(ROOT)).free>2<<30
    assert not any((p.info['name'] or '').lower()=='blender.exe' for p in psutil.process_iter(['name']))
    previous=read(AUDIO+'/current_handoff_and_result_v1.json');assert previous['remaining_audio_alignment_sources']==0
    audio=read(previous['trial_audio_binding']['path'])['trials'][0];public=read('logs/c010_existing_pairing_readiness_retry1_20261021/trial_metadata_v1.json')['trials'][0];assert audio['trial_id']==public['trial_id']=='t_0586655e84135c411edc'
    old=read(OLD+'/integration_plan_v1.json');alternatives={}
    for side in ('left','right'):
        a=next(a for a in old['assignments'] if a['trial_id']==audio['trial_id'] and a['side']==side);c=old['compositions'][a['composition_index']]
        assert c['source_index']==0 and a['expression_component']==public['alternatives'][side]['expression_component'] and a['gesture_component']==public['alternatives'][side]['gesture_component']
        assert old['faces'][c['expression_index']]['recipe']=='zero' and old['faces'][c['expression_index']]['seed']==144123 and old['gestures'][c['gesture_index']]['recipe']=='zero'
        alternatives[side]=dict(c,composition_index=a['composition_index'])
    assert alternatives['left']['expression_index']==alternatives['right']['expression_index']
    capture_plan=read('logs/c010_existing_pairing_readiness_retry1_20261021/CPU_plan_v1.json')
    inputs=[bind(p) for p in (SELF,SCRIPT,str(BLENDER),'assets/render_c010_unified_preview_v1.py','logs/c010_unified_preview_20261021/paired_animation_v1.blend',
        'assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json',OLD+'/integration_plan_v1.json',OLD+'/geometry_inputs_v1.npz',OLD+'/actual_shared_camera_projection_v1.json',OLD+'/all_composition_geometry_v1.json',
        AUDIO+'/trial_audio_bindings_v1.json',AUDIO+'/current_handoff_and_result_v1.json','logs/c010_existing_pairing_readiness_retry1_20261021/trial_metadata_v1.json')]
    textures=read('logs/c010_shared_layout_benchmark_20261021/external_image_dependency_readback_v1.json')['bindings'];inputs+=textures+[audio['PCM_binding'],capture_plan['stats_binding']]+[r['binding'] for r in capture_plan['captures'] if r['recipe']=='zero']
    for b in inputs:check(b)
    OUT.mkdir();save('render_plan_v1.json',dict(status='ONE_FIRST_FROZEN_TRIAL_ONLY',trial_id=audio['trial_id'],source_index=0,recipe='zero',face_seed=144123,alternatives=alternatives,
        input_bindings=inputs,external_texture_bindings=textures,PCM_binding=audio['PCM_binding'],original_trial_metadata_binding=bind('logs/c010_existing_pairing_readiness_retry1_20261021/trial_metadata_v1.json'),
        integration_plan_binding=bind(OLD+'/integration_plan_v1.json'),geometry_inputs_binding=bind(OLD+'/geometry_inputs_v1.npz'),geometry_binding=bind(OLD+'/all_composition_geometry_v1.json'),camera_binding=bind(OLD+'/actual_shared_camera_projection_v1.json'),
        display_transfer=dict(face_clip=[0,1],eyeWide_scale=.25,eyeWide_max=.20,head_scale=1,head_cap=None,smoothing=False),
        selection='First row of original frozen trial order; no selection by score or image.',frames=60,fps=15,images=240,CPU_seconds=1200,RSS_limit_bytes=3<<30,CPU_threads=4,
        full_batch_started=False,no_model_calls=True,no_training=True,no_ratings=True,neutral_video_labels=['A','B'],not_secure_blinding=True))
    start=time.monotonic();peak=0;reason=None
    with (OUT/'CPU_render_stdout_v1.txt').open('xb') as log:
        child=subprocess.Popen([str(BLENDER),'--background','--factory-startup','--disable-autoexec',str(ROOT/'logs/c010_unified_preview_20261021/paired_animation_v1.blend'),'--python-exit-code','1','--python',str(ROOT/SCRIPT)],cwd=str(ROOT),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4'),stdout=log,stderr=subprocess.STDOUT)
        p=psutil.Process(child.pid);birth=p.create_time();save('owned_process_start_v1.json',dict(pid=child.pid,birth=birth,CPU_seconds=1200,parent_pid=os.getpid()))
        try:
            while child.poll() is None:
                try:peak=max(peak,p.memory_info().rss)
                except psutil.NoSuchProcess:pass
                if time.monotonic()-start>1200:reason='1200-second cap'
                if peak>3<<30:reason='3GiB RSS cap'
                if (OUT/'STOP.json').exists():reason='STOP'
                if reason:child.kill();break
                time.sleep(.5)
            code=child.wait(timeout=15)
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    for b in inputs:check(b)
    save('CPU_process_exit_v1.json',dict(returncode=code,stop_reason=reason,pid=child.pid,birth=birth,elapsed_seconds=time.monotonic()-start,peak_RSS_bytes=peak,process_exited_and_reaped=True,all_inputs_unchanged=True,new_model_calls=0,new_updates=0))
    print(json.dumps(dict(returncode=code,elapsed_seconds=time.monotonic()-start,peak_RSS_bytes=peak)));assert code==0 and reason is None,'See own stdout'
if __name__=='__main__':main()
