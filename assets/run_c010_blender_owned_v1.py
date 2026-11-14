# -*- coding: utf-8 -*-
"""One owned headless Blender at a time, CPU memory/deadline/STOP and original asset hashes."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time
import psutil
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_unified_preview_20261021'
BLENDER=Path('F:/steam/steamapps/common/Blender/blender.exe')
ASSET=ROOT/'assets/face_models/microsoft_rocketbox_female_adult_01_arkit/rocketbox_arkit_clean_eyes_no_cards.blend'
def binding(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())
def main():
    assert psutil.virtual_memory().available>6<<30, 'Need6GiB available before rendering'
    assert not any(p.info['name'].lower()=='blender.exe' for p in psutil.process_iter(['name']) if p.info['name']), 'No concurrent Blender'
    video='--video' in sys.argv
    tag='video' if video else 'bake_review'
    script=ROOT/('assets/render_c010_saved_animation_v1.py' if video else 'assets/render_c010_unified_preview_v1.py')
    scene=OUT/'paired_animation_v1.blend' if video else ASSET
    frozen=[binding(p) for p in (ASSET,BLENDER,script,OUT/'render_payload_v1.json')]
    cmd=[str(BLENDER),'--background','--factory-startup','--disable-autoexec',str(scene),'--python-exit-code','1','--python',str(script)]
    start=time.monotonic();peak=0;reason=None
    with (OUT/(tag+'_stdout_v1.txt')).open('xb') as log:
        child=subprocess.Popen(cmd,cwd=str(ROOT),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4'),stdout=log,stderr=subprocess.STDOUT)
        proc=psutil.Process(child.pid);birth=proc.create_time()
        try:
            while child.poll() is None:
                try:peak=max(peak,proc.memory_info().rss)
                except psutil.NoSuchProcess:pass
                if time.monotonic()-start>600:reason='600-second deadline'
                if (OUT/'STOP.json').exists():reason='STOP'
                if peak>8<<30:reason='8GiB RSS limit'
                if reason:
                    child.kill();break
                time.sleep(.5)
            code=child.wait(timeout=15)
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    assert all(binding(Path(b['path']))==b for b in frozen), 'Original assets and input changed'
    receipt=dict(returncode=code,stop_reason=reason,pid=child.pid,birth=birth,elapsed_seconds=time.monotonic()-start,
        peak_RSS_bytes=peak,process_exited_and_reaped=True,original_asset_unchanged=True,frozen=frozen,
        new_model_calls=0,new_updates=0,render_backend='Cycles CPU; CUDA hidden')
    with (OUT/(tag+'_process_exit_v1.json')).open('x',encoding='utf8') as f:json.dump(receipt,f,sort_keys=True)
    print(json.dumps(receipt,ensure_ascii=False))
    assert code==0 and reason is None, 'Blender failed; see own stdout'
if __name__=='__main__':main()
