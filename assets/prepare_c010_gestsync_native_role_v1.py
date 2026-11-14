"""One bounded public-source/input preparation; no third-party code execution."""
import ast
import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_gestsync_native_role_20261102'
GH='36a4759734ba592bcee3f6756f149817f21a9bb8'

def save(name,obj):
    p=OUT/name
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')

def get(url,cap):
    request=urllib.request.Request(url,headers={'User-Agent':'DiffSHEG-bounded-GestSync-review'})
    with urllib.request.urlopen(request,timeout=20) as response:
        value=response.read(cap+1)
    if len(value)>cap:raise ValueError('Acquisition byte cap exceeded')
    return value

def fetch(job):
    relative,url,cap=job
    try:
        data=get(url,cap)
        p=OUT/relative;p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:f.write(data)
        return dict(status='SAVED',path=str(p),url=url,bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    except Exception as e:
        return dict(status='TECHNICAL_STOP',path=relative,url=url,error=repr(e))

def main():
    OUT.mkdir(exist_ok=False)
    save('scope_v1.json',dict(status='BOUNDED_ROLE_AND_INPUT_PREPARATION',github_revision=GH,
        role='Independent audio/gesture temporal-offset observation only; not amplitude, jitter, pose or semantics teacher.',
        distinction='Previously known GestSync weights were rejected as a replacement for JEGAL; no completed standalone synchrony panel was located in the bounded history lookup.',
        scope=['Pinned official source snapshots','Three official lag-labelled samples','HF weight metadata only','Freeze native validation question after source review'],
        limits=dict(weight_payload_downloads=0,model_calls=0,training_updates=0,third_party_execution=0,dependency_installs=0),
        retry=False,old_quality_STOP=True))
    hf=json.loads(get('https://huggingface.co/api/spaces/sindhuhegde/gestsync',1<<20))
    revision=hf['sha']
    tree=json.loads(get('https://huggingface.co/api/spaces/sindhuhegde/gestsync/tree/'+revision+'?recursive=true',1<<20))
    model=next(x for x in tree if x['path']=='model_rgb.pth')
    save('official_metadata_v1.json',dict(github_revision=GH,hf_revision=revision,
        hf_url='https://huggingface.co/spaces/sindhuhegde/gestsync',weight_metadata=model,
        hf_model_payload_downloaded=False,public_tree=tree))
    code=['README.md','inference_syncoffset.py','sync_models/gestsync_models.py','sync_models/modules.py','utils/audio_utils.py','requirements.txt']
    jobs=[('github/'+p,'https://raw.githubusercontent.com/Sindhu-Hegde/gestsync/'+GH+'/'+p,1<<20) for p in code]
    jobs += [('hf/'+p,'https://huggingface.co/spaces/sindhuhegde/gestsync/resolve/'+revision+'/'+p,1<<20) for p in ['app.py','sync_models/gestsync_models.py','requirements.txt']]
    jobs += [('samples/sync_sample_%d.mp4'%i,'https://raw.githubusercontent.com/Sindhu-Hegde/gestsync/'+GH+'/samples/sync_sample_%d.mp4'%i,8<<20) for i in (1,2,3)]
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(fetch,jobs))
    save('acquisition_v1.json',dict(rows=rows,all_saved=all(x['status']=='SAVED' for x in rows)))
    if not all(x['status']=='SAVED' for x in rows):
        print(json.dumps({'status':'TECHNICAL_STOP_NO_AUTOMATIC_RETRY','saved':sum(x['status']=='SAVED' for x in rows)}));return
    s=(OUT/'github/inference_syncoffset.py').read_text(encoding='utf-8')
    tree_ast=ast.parse(s)
    wanted=['create_online_sync_negatives','calc_optimal_av_offset','load_rgb_masked_frames','load_spectrograms','calc_av_scores','calc_att_map']
    functions={n.name:dict(start=n.lineno,end=n.end_lineno,source=ast.get_source_segment(s,n)) for n in tree_ast.body if isinstance(n,ast.FunctionDef) and n.name in wanted}
    assert set(functions)==set(wanted)
    save('source_functions_v1.json',dict(functions=functions,
        gh_hf_model_source_bytes_equal=(OUT/'github/sync_models/gestsync_models.py').read_bytes()==(OUT/'hf/sync_models/gestsync_models.py').read_bytes(),
        code_executed=False))
    print(json.dumps({'status':'PUBLIC_SOURCES_AND_THREE_NATIVE_INPUTS_SAVED','files':len(rows),'hf_revision':revision,'weight_bytes_downloaded':0,'model_calls':0,'training_updates':0}))

if __name__=='__main__':main()
