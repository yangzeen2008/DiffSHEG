# -*- coding: utf-8 -*-
"""Freeze existing endpoints and supervise one CPU-only Blender render."""
from pathlib import Path
import hashlib,json,os,subprocess,time,runpy
import numpy as np
import psutil
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1];NS='logs/c010_E9_zero_same_source_preview_retry1_20261021';OUT=ROOT/NS
SCOPE='logs/c010_existing_E9_motion_comparison_20261021/next_single_preview_plan_v1.json'
SCRIPT='assets/render_c010_E9_zero_preview_v2.py';BLENDER=Path('F:/steam/steamapps/common/Blender/blender.exe')


def read(p):return json.loads((ROOT/p).read_text('utf8'))


def bind(p):
    path=Path(p);path=path if path.is_absolute() else ROOT/path;h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=p,bytes=path.stat().st_size,sha256=h.hexdigest())


def check(b):assert bind(b['path'])==b,b['path']


def save(n,o):
    with (OUT/n).open('x',encoding='utf8') as f:json.dump(o,f,sort_keys=True,allow_nan=False)


def load(b,keys):
    check(b)
    with np.load(ROOT/b['path'],allow_pickle=False) as z:return {k:z[k].copy() for k in keys}


def main():
    assert not OUT.exists() and psutil.virtual_memory().available>6<<30 and psutil.disk_usage(str(ROOT)).free>2<<30
    assert not any((p.info['name'] or '').lower()=='blender.exe' for p in psutil.process_iter(['name']))
    scope=read(SCOPE)
    for k in ('comparison_result_binding','identity_binding','raw_existing_input_plan_binding','scene_binding','camera_binding','PCM_binding'):check(scope[k])
    prior=read(scope['comparison_result_binding']['path']);assert prior['source_index']==6 and prior['current_descriptor_replay_max_error']==0
    plan=read(scope['raw_existing_input_plan_binding']['path']);assert scope['seed']==144123 and plan['old_seed_axis_order'][0]==144123
    integration='logs/c010_all_pair_layout_audit_retry1_20261021/integration_plan_v1.json';source=read(integration)['sources'][6]
    cap=next(c for c in plan['current_capture_bindings'] if c['recipe']=='zero' and c['seed']==144123)
    current=load(cap['binding'],('committed',))['committed'][6].astype(float)
    old=load(plan['old_archive_binding'],('step_50',))['step_50'];assert list(old.shape)==plan['old_output_expected_shape']
    existing=np.concatenate([old[0,1,w,a:b] for w,(a,b) in enumerate(plan['commit_slices'])]).astype(float)
    stat_keys=('aa_mean','aa_std','face_mean','face_std')
    oldstats=load(plan['old_input_bank_binding'],stat_keys);currentstats=load(plan['current_stats_binding'],stat_keys)
    util=runpy.run_path(str(ROOT/'assets/diagnose_c010_temporal_motion_v1.py'));quats=[];faces=[];parity=[]
    for label,normalized,stats,group in [('left',current,currentstats,'zero'),('right',existing,oldstats,'E9_existing')]:
        aa=(normalized[:,:141]*np.maximum(stats['aa_std'].astype(float),.01)+stats['aa_mean'].astype(float)).reshape(60,47,3)
        # E9 std was already floored in its bank; preserve its stored decode values exactly.
        if group=='E9_existing':aa=(normalized[:,:141]*stats['aa_std'].astype(float)+stats['aa_mean'].astype(float)).reshape(60,47,3)
        _,world,positions=util['fk'](aa,source);q=np.roll(Rotation.from_matrix(world.reshape(-1,3,3)).as_quat(),1,axis=1).reshape(60,len(source['nodes']),4)
        face=normalized[:,141:]*stats['face_std'].astype(float)+stats['face_mean'].astype(float);quats.append(q);faces.append(face)
        index={n['name']:i for i,n in enumerate(source['nodes'])}
        for joint in ('Head','LeftHand','RightHand'):
            m=util['metric'](positions[:,index[joint]]);ref=next(x for x in prior['position_metrics'] if x['group']==group and x['seed']==144123 and x['joint']==joint)
            err=max(abs(m[k]-ref[k]) for k in ('median_step_m','max_step_m','rms_acceleration_m_s2'));assert err<1e-12;parity.append(dict(side=label,joint=joint,max_descriptor_error=err))
    textures=read('logs/c010_shared_layout_benchmark_20261021/external_image_dependency_readback_v1.json')['bindings']
    inputs=[bind(p) for p in ('assets/run_c010_E9_zero_preview_v2.py',SCRIPT,SCOPE,str(BLENDER),integration,'assets/diagnose_c010_temporal_motion_v1.py','assets/render_c010_unified_preview_v1.py',
           'assets/face_models/microsoft_rocketbox_female_adult_01_arkit/arkit_channel_map.json')]
    inputs += [scope[k] for k in ('comparison_result_binding','identity_binding','raw_existing_input_plan_binding','scene_binding','camera_binding','PCM_binding')]
    inputs += [cap['binding'],plan['old_archive_binding'],plan['old_input_bank_binding'],plan['current_stats_binding']]+textures
    for b in inputs:check(b)
    OUT.mkdir()
    with (OUT/'render_payload_v1.npz').open('xb') as f:np.savez(f,quaternions=np.asarray(quats),raw_faces=np.asarray(faces))
    save('render_plan_v1.json',dict(status='ONE_CPU_SAME_SOURCE_DIAGNOSTIC_ONLY',clip=scope['clip'],source_index=6,seed=144123,frames=60,fps=15,
        labels=scope['left']['label']+' | '+scope['right']['label'],input_bindings=inputs,external_texture_bindings=textures,
        integration_plan_binding=bind(integration),payload_binding=bind(NS+'/render_payload_v1.npz'),scene_binding=scope['scene_binding'],
        camera_binding=scope['camera_binding'],PCM_binding=scope['PCM_binding'],source_FK_descriptor_parity=parity,
        display_transfer=dict(face_clip=[0,1],eyeWide_scale=.25,eyeWide_max=.20,head_scale=1,head_cap=None,smoothing=False),
        CPU_render_seconds=1050,RSS_limit_bytes=3<<30,CPU_threads=4,new_model_calls=0,new_updates=0,ratings=0,matched_noise=False))
    began=time.monotonic();peak=0;reason=None;last_report=-30
    with (OUT/'CPU_render_stdout_v1.txt').open('xb') as log:
        child=subprocess.Popen([str(BLENDER),'--background','--factory-startup','--disable-autoexec',str(ROOT/scope['scene_binding']['path']),'--python-exit-code','1','--python',str(ROOT/SCRIPT)],
            cwd=str(ROOT),env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4'),stdout=log,stderr=subprocess.STDOUT)
        process=psutil.Process(child.pid);birth=process.create_time();save('owned_process_start_v1.json',dict(pid=child.pid,birth=birth,parent_pid=os.getpid(),CPU_render_seconds=1050,RSS_limit_bytes=3<<30))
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
                    print(json.dumps(dict(progress,phase='CPU render',controller_elapsed_seconds=round(elapsed,1),peak_RSS_MiB=round(peak/2**20,1))),flush=True);last_report=elapsed
                time.sleep(.5)
            code=child.wait(timeout=15)
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=15)
    for b in inputs:check(b)
    save('CPU_process_exit_v1.json',dict(returncode=code,stop_reason=reason,pid=child.pid,birth=birth,elapsed_seconds=time.monotonic()-began,peak_RSS_bytes=peak,
        process_exited_and_reaped=True,all_inputs_unchanged=True,new_model_calls=0,new_updates=0))
    print(json.dumps(dict(status='CPU_RENDER_EXIT',returncode=code,seconds=time.monotonic()-began,peak_RSS_MiB=peak/2**20)),flush=True)
    assert code==0 and reason is None,'See own CPU_render_stdout_v1.txt'


if __name__=='__main__':main()
