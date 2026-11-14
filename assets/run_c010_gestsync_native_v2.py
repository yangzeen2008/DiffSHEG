"""Bounded frozen GestSync native panel; no training or DiffSHEG data."""
import ast
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_gestsync_native_role_20261102'
RUN=OUT/'execution_v2'

def save(name,data):
    with (RUN/name).open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def bind(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def environment():
    os.environ['YOLO_CONFIG_DIR']=str(OUT/'yolo_config')
    os.environ['YOLO_AUTOINSTALL']='false'
    os.environ['MPLCONFIGDIR']=str(OUT/'matplotlib_config')
    os.environ['NUMBA_CACHE_DIR']=str(OUT/'numba_cache')
    os.environ['OMP_NUM_THREADS']='2'
    sys.path.insert(0,str(OUT/'runtime_deps'))
    sys.path.insert(0,str(OUT/'github'))
    sys.path.append(str(ROOT))

def source_functions(path,names,namespace):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    for node in nodes:
        if node.name=='preprocess_video':
            targets=[n for n in ast.walk(node) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='frame' and isinstance(n.iter,ast.Subscript) and isinstance(n.iter.value,ast.Name) and n.iter.value.id=='person_videos']
            assert len(targets)==1
            targets[0].iter=ast.Name(id='all_frames',ctx=ast.Load())
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),namespace)

def build_namespace(count=None):
    import numpy as np
    import torch,cv2,librosa
    from decord import VideoReader,cpu
    from protobuf_to_dict import protobuf_to_dict
    ns=dict(np=np,torch=torch,cv2=cv2,librosa=librosa,VideoReader=VideoReader,cpu=cpu,
            protobuf_to_dict=protobuf_to_dict,subprocess=subprocess,os=os,
            args=SimpleNamespace(num_avg_frames=50,n_negative_samples=100),
            device=torch.device('cuda' if count else 'cpu'))
    audio=ast.parse((OUT/'github/utils/audio_utils.py').read_text(encoding='utf-8'))
    fn=next(n for n in audio.body if isinstance(n,ast.FunctionDef) and n.name=='wav2filterbanks')
    calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='torch' and n.func.attr=='stft']
    assert len(calls)==1 and not any(k.arg=='return_complex' for k in calls[0].keywords)
    calls[0].keywords.append(ast.keyword(arg='return_complex',value=ast.Constant(False)))
    ns['audio_opts']=dict(sample_rate=16000,n_fft=512,win_length=320,hop_length=160,n_mel=80)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'native_audio_explicit_legacy_stft','exec'),ns)
    source_functions(OUT/'github/utils/inference_utils.py',['run_func_in_parts','logsoftmax_2d'],ns)
    names=['preprocess_video','load_video_frames','get_keypoints','check_visible_gestures',
           'load_spectrograms','load_rgb_masked_frames','create_online_sync_negatives',
           'calc_optimal_av_offset','calc_av_scores','calc_att_map']
    source_functions(OUT/'github/inference_syncoffset.py',names,ns)
    tree=ast.parse((OUT/'github/inference_syncoffset.py').read_text(encoding='utf-8'))
    mask=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='load_rgb_masked_frames'))
    stop=next(i for i,n in enumerate(mask.body) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and n.value.args and isinstance(n.value.args[0],ast.ListComp))
    mask.name='mask_without_window_materialization'
    mask.body=mask.body[:stop]+[ast.Return(value=ast.Tuple(elts=[ast.Name(id='input_frames',ctx=ast.Load()),ast.Name(id='orig_masked_frames',ctx=ast.Load())],ctx=ast.Load()))]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[mask],type_ignores=[])),'native_mask_prefix_only','exec'),ns)
    if count:
        import mediapipe as mp
        from ultralytics import YOLO
        graphs=[]
        def yolo_factory(ignored_path):
            assert ignored_path=='yolov9c.pt'
            model=YOLO(str(OUT/'yolov9c.pt'))
            def before(m,args):count('detector_model_forward',len(args[0]) if args else None)
            model.model.register_forward_pre_hook(before)
            class Detector:
                def __call__(self,frame,verbose=False):
                    count('detector_request',1)
                    result=model(frame,verbose=verbose,device=0)
                    clip=ns['active_sample']
                    destination=RUN/clip/'detector_boxes_v2.jsonl'
                    with destination.open('a',encoding='utf-8') as f:
                        f.write(json.dumps(dict(index=sum(1 for _ in destination.open(encoding='utf-8')) if destination.exists() else 0,boxes=result[0].boxes.data.cpu().tolist()))+'\n')
                    return result
            return Detector()
        def holistic_factory(**kwargs):
            graph=mp.solutions.holistic.Holistic(**kwargs);graphs.append(graph)
            class Graph:
                def process(self,frame):count('landmark_graph_process',1);return graph.process(frame)
            return Graph()
        ns['YOLO']=yolo_factory
        ns['os']=SimpleNamespace(path=os.path,remove=lambda path:None)
        ns['mp_holistic']=SimpleNamespace(Holistic=holistic_factory)
        ns['owned_graphs']=graphs
    return ns

def cpu_review():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    environment()
    import numpy as np
    ns=build_namespace()
    frames=np.arange(35*128*32*3,dtype=np.uint8).reshape(35,128,32,3)
    kp=dict(kps=[dict(face=None) for _ in range(35)],resolution=frames[0].shape)
    original,n,masked=ns['load_rgb_masked_frames'](frames.copy(),kp,width=32,height=128)
    streamed,masked2=ns['mask_without_window_materialization'](frames.copy(),kp,width=32,height=128)
    assert n==11 and np.array_equal(masked,masked2)
    assert all(np.array_equal(original[i],streamed[i:i+25]) for i in range(n))
    # Read actual audio and freeze all lag grids before any neural work.
    from scipy.io import wavfile
    panel=json.loads((OUT/'native_panel_v1.json').read_text(encoding='utf-8'))
    grids=[]
    for row in panel['rows']:
        folder=RUN/row['id'];folder.mkdir()
        wav=folder/'source_audio.wav'
        subprocess.run(['ffmpeg','-v','error','-n','-i',row['cfr25_sample']['path'],'-map','0:a:0','-ac','1','-ar','16000','-c:a','pcm_s16le',str(wav)],check=True,timeout=20)
        sr,samples=wavfile.read(str(wav));assert sr==16000
        # stft(center=True) has floor(N/160)+1 steps; original drops its last.
        mel_length=len(samples)//160
        audio_windows=min(row['cfr25_sample']['video_window_count'],max(0,(mel_length-100)//4+1))
        count=min(21,(audio_windows-50)//5+1);assert count>0
        pos=(count//2)*5;grid=[i*5-pos for i in range(count)]
        assert row['official_offset_frames'] in grid
        grids.append(dict(id=row['id'],audio_samples=len(samples),mel_length=mel_length,
                          audio_windows=audio_windows,video_windows=row['cfr25_sample']['video_window_count'],lag_grid=grid))
    save('cpu_review_v1.json',dict(status='PASS_NEW_STREAMING_ADAPTER_AND_PREMODEL_GRIDS',
        all_11_native_windows_identical=True,grids=grids,
        audio_compatibility='Original torch.stft with explicit return_complex=False only',model_calls=0))
    print('CPU_REVIEW_PASS',flush=True)

def worker():
    environment()
    import numpy as np
    import torch
    from sync_models.gestsync_models import Transformer_RGB
    torch.set_num_threads(2);torch.manual_seed(20261102)
    torch.set_grad_enabled(False)
    torch.cuda.set_per_process_memory_fraction(0.65,0)
    started=time.monotonic();counts={};ledger=RUN/'model_calls_v1.jsonl'
    limits=dict(detector_request=289,detector_model_forward=295,landmark_graph_process=289,
                video_tower=121,audio_tower=121,score_head=2)
    def count(kind,batch):
        counts[kind]=counts.get(kind,0)+1
        assert counts[kind]<=limits[kind],(kind,counts)
        with ledger.open('a',encoding='utf-8') as f:f.write(json.dumps(dict(kind=kind,index=counts[kind],batch=batch,elapsed=time.monotonic()-started))+'\n')
        assert time.monotonic()-started<600
        assert torch.cuda.memory_allocated()<=6*(1<<30) and torch.cuda.memory_reserved()<=8*(1<<30)
    ns=build_namespace(count)
    model=Transformer_RGB()
    checkpoint=torch.load(str(OUT/'model_rgb.pth'),map_location='cpu',weights_only=True)
    state={k.replace('module.',''):v for k,v in checkpoint['state_dict'].items()}
    model.load_state_dict(state,strict=True);del checkpoint,state
    model=model.cuda().eval();model.requires_grad_(False)
    def state_hash():
        h=hashlib.sha256()
        for k,v in sorted(model.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before=state_hash();ns['model']=model
    model.logits_scale.register_forward_pre_hook(lambda m,a:count('score_head',len(a[0])))
    review=json.loads((RUN/'cpu_review_v1.json').read_text(encoding='utf-8'))
    panel=json.loads((OUT/'native_panel_v1.json').read_text(encoding='utf-8'))
    rows=[]
    for row,grid in zip(panel['rows'][1:],review['grids'][1:]):
        folder=RUN/row['id'];ns['active_sample']=row['id'];print('PREPROCESS',row['id'],flush=True)
        wav,fps,video=ns['preprocess_video'](row['cfr25_sample']['path'],str(folder))
        assert fps==25
        frames=ns['load_video_frames'](video)
        assert len(frames)==row['cfr25_sample']['frames'],'Dropped detector frames would alter timing'
        kp=ns['get_keypoints'](frames)
        for graph in ns['owned_graphs']:graph.close()
        ns['owned_graphs'].clear()
        ns['check_visible_gestures'](kp)
        normalized,masked=ns['mask_without_window_materialization'](frames,kp)
        ns['cv2'].imwrite(str(folder/'masked_midpoint.png'),ns['cv2'].cvtColor(masked[len(masked)//2],ns['cv2'].COLOR_RGB2BGR))
        spec,_=ns['load_spectrograms'](wav,grid['video_windows'],window_frames=25)
        assert len(spec)==grid['audio_windows'],(len(spec),grid)
        del kp,masked,frames
        print('EMBED',row['id'],grid['video_windows'],len(spec),flush=True)
        vids=[];auds=[]
        with torch.inference_mode():
            for i in range(0,grid['video_windows'],2):
                batch=np.stack([normalized[k:k+25] for k in range(i,min(i+2,grid['video_windows']))])
                tensor=torch.tensor(batch.transpose(0,4,1,2,3),dtype=torch.float32,device='cuda')
                count('video_tower',len(batch));value=model.forward_vid(tensor).mean(-1).unsqueeze(-1)
                vids.append(value.cpu());del tensor,value,batch
            for i in range(0,len(spec),2):
                tensor=torch.tensor(spec[i:i+2],dtype=torch.float32,device='cuda').unsqueeze(1).transpose(2,3)
                count('audio_tower',len(tensor));value=model.forward_aud(tensor)
                auds.append(value.cpu());del tensor,value
            v=torch.nn.functional.normalize(torch.cat(vids),p=2,dim=1).squeeze(-1).T.unsqueeze(0).cuda()
            a=torch.nn.functional.normalize(torch.cat(auds),p=2,dim=1).squeeze(-1).T.unsqueeze(0).unsqueeze(1).cuda()
            vs,aa,pos,stride=ns['create_online_sync_negatives'](v,a)
            assert [i*stride-pos for i in range(aa.shape[1])]==grid['lag_grid']
            scores,_=ns['calc_av_scores'](vs,aa)
            curve=scores.cpu().flatten().tolist();assert len(curve)==len(grid['lag_grid'])
            index=int(scores.argmax().item());pred=index*stride-pos
            order=sorted(curve,reverse=True)
            result=dict(id=row['id'],expected=row['official_offset_frames'],predicted=pred,
                error=pred-row['official_offset_frames'],lag_grid=grid['lag_grid'],scores=curve,
                top2_gap=order[0]-order[1],top_ties=sum(x==order[0] for x in curve),
                score_range=max(curve)-min(curve),counts_so_far=counts.copy())
            save(row['id']+'_result_v1.json',result);rows.append(result)
            print('RESULT',json.dumps(result),flush=True)
        del normalized,spec,vids,auds,v,a,vs,aa,scores
        import gc
        gc.collect();torch.cuda.empty_cache()
    after=state_hash();assert before==after
    passed=all(abs(r['error'])<=5 and (r['expected']==0 or r['predicted']*r['expected']>0) for r in rows)
    save('worker_result_v1.json',dict(status='COMPLETE',rows=rows,native_necessary_check=passed,
        model_state_before=before,model_state_after=after,counts=counts,training_updates=0,
        elapsed_seconds=time.monotonic()-started,peak_cuda_allocated=torch.cuda.max_memory_allocated(),peak_cuda_reserved=torch.cuda.max_memory_reserved()))

def owner():
    sys.path.insert(0,str(ROOT))
    from utils.rollout_process_supervisor import _WindowsJob
    assert (RUN/'cpu_review_v1.json').exists() and not (RUN/'owner_result_v1.json').exists()
    plan=json.loads((RUN/'execution_plan_v1.json').read_text(encoding='utf-8'))
    for b in plan['bindings']:assert bind(Path(b['path']))==b
    job=_WindowsJob();process=None;started=time.monotonic();peak=0;reason=None
    try:
        with (RUN/'worker_v1.log').open('x',encoding='utf-8') as log:
            process=subprocess.Popen([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8',str(Path(__file__).resolve()),'worker'],
                cwd=str(RUN),stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW|0x00000004)
            job.attach_and_resume(process)
            while process.poll() is None:
                members=job.members();rss=sum(x['rss_bytes'] for x in members.values());peak=max(peak,rss)
                if time.monotonic()-started>660:reason='OWNER_TIMEOUT'
                if rss>8*(1<<30):reason='JOB_RSS_LIMIT'
                if reason:job.hard_stop();break
                time.sleep(0.25)
            process.wait(timeout=5)
    finally:
        remaining=job.members()
        if remaining:job.hard_stop()
        job.close()
        save('owner_result_v1.json',dict(status=reason or ('COMPLETE' if process and process.returncode==0 else 'WORKER_TECHNICAL_STOP'),
            pid=process.pid if process else None,exit_code=process.returncode if process else None,
            elapsed_seconds=time.monotonic()-started,job_peak_rss_bytes=peak,remaining_before_job_close=list(remaining),automatic_retry=False))
    print((RUN/'owner_result_v1.json').read_text(encoding='utf-8'),flush=True)

if __name__=='__main__':
    try:
        {'cpu':cpu_review,'worker':worker,'owner':owner}[sys.argv[1]]()
    except BaseException:
        if RUN.exists():
            p=RUN/(sys.argv[1]+'_failure_v1.txt')
            if not p.exists():p.write_text(traceback.format_exc(),encoding='utf-8')
        raise
