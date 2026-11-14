# -*- coding: utf-8 -*-
"""Owned, CPU-only twelve-frame rendering benchmark with independent stop cap."""
from pathlib import Path
import hashlib,json,os,subprocess,time
import psutil
ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_shared_layout_benchmark_20261021';OUT=ROOT/NS
OLD='logs/c010_all_pair_layout_audit_retry1_20261021';PRE='logs/c010_unified_preview_20261021'
SELF='assets/run_c010_shared_layout_benchmark_v1.py';SCRIPT='assets/render_c010_shared_layout_benchmark_v1.py';BLENDER=Path('F:/steam/steamapps/common/Blender/blender.exe')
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
    assert not OUT.exists(),'Exclusive new namespace';available=psutil.virtual_memory().available;assert available>6<<30
    assert not any((p.info['name'] or '').lower()=='blender.exe' for p in psutil.process_iter(['name']))
    old=read(OLD+'/current_handoff_and_result_v1.json');assert old['status']=='48_TRIAL_SHARED_GEOMETRY_AND_BUDGET_AUDIT_COMPLETE'
    inputs=[old[k] for k in ('camera_binding','geometry_binding','plan_binding')]+[bind(p) for p in (SELF,SCRIPT,str(BLENDER),PRE+'/paired_animation_v1.blend',PRE+'/render_payload_v1.json','assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json')]
    # The saved scene uses packed textures; bind all explicitly named external dependencies too.
    for b in inputs:check(b)
    OUT.mkdir();save('render_plan_v1.json',dict(status='TWELVE_FIXED_FRAMES_CPU_BENCHMARK',frames=[1,30,60],variants=['original','shuffled'],views=['body','face'],
        input_bindings=inputs,camera_binding=old['camera_binding'],scene_binding=bind(PRE+'/paired_animation_v1.blend'),available_RAM_bytes=available,
        CPU_seconds=300,RSS_limit_bytes=3<<30,source_selection='Prior fixed first source/model/anchor, not selected from scores or new geometry.',
        no_full_batch=True,no_models=True,no_training=True,no_ratings=True,CPU_threads=4))
    start=time.monotonic();peak=0;reason=None
    with (OUT/'CPU_render_stdout_v1.txt').open('xb') as log:
        child=subprocess.Popen([str(BLENDER),'--background','--factory-startup','--disable-autoexec',str(ROOT/PRE/'paired_animation_v1.blend'),'--python-exit-code','1','--python',str(ROOT/SCRIPT)],cwd=str(ROOT),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4'),stdout=log,stderr=subprocess.STDOUT)
        p=psutil.Process(child.pid);birth=p.create_time()
        try:
            while child.poll() is None:
                try:peak=max(peak,p.memory_info().rss)
                except psutil.NoSuchProcess:pass
                if time.monotonic()-start>300:reason='300-second deadline'
                if peak>3<<30:reason='3GiB RSS cap'
                if (OUT/'STOP.json').exists():reason='STOP'
                if reason:child.kill();break
                time.sleep(.25)
            code=child.wait(timeout=15)
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    for b in inputs:check(b)
    save('CPU_process_exit_v1.json',dict(returncode=code,stop_reason=reason,pid=child.pid,birth=birth,elapsed_seconds=time.monotonic()-start,peak_RSS_bytes=peak,
        process_exited_and_reaped=True,all_bound_inputs_unchanged=True,render_backend='Cycles CPU',new_model_calls=0,new_updates=0))
    print(json.dumps(dict(returncode=code,elapsed_seconds=time.monotonic()-start,peak_RSS_bytes=peak)))
    assert code==0 and reason is None,'See own stdout'
if __name__=='__main__':main()
