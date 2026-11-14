"""Single bounded, SHA-verified public checkpoint download; never loads it."""
import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_gestsync_native_role_20261102'

def main():
    metadata=json.loads((OUT/'official_metadata_v1.json').read_text(encoding='utf-8'))
    expected=metadata['weight_metadata']['lfs']
    assert expected['size']==338009918 and expected['oid']=='1d17008421dbb6027166998f02cadddd10c2cad9ae2ef00380ea2f6af56cd585'
    target=OUT/'model_rgb.pth';partial=OUT/'model_rgb.pth.partial'
    receipt=OUT/'weight_acquisition_v1.json'
    assert not any(p.exists() for p in (target,partial,receipt))
    url='https://huggingface.co/spaces/sindhuhegde/gestsync/resolve/'+metadata['hf_revision']+'/model_rgb.pth'
    started=time.monotonic();count=0;digest=hashlib.sha256()
    result=dict(url=url,expected_sha256=expected['oid'],expected_bytes=expected['size'],retry=False,
                checkpoint_loaded=False,model_calls=0,training_updates=0)
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'DiffSHEG-bounded-GestSync-acquisition'})
        with urllib.request.urlopen(req,timeout=20) as r,partial.open('xb') as f:
            while True:
                if time.monotonic()-started>90:raise TimeoutError('90-second total download limit')
                block=r.read(1<<20)
                if not block:break
                count+=len(block)
                if count>expected['size']:raise ValueError('Weight exceeds exact official byte size')
                f.write(block);digest.update(block)
        assert count==expected['size'] and digest.hexdigest()==expected['oid']
        partial.rename(target)
        result.update(status='VERIFIED_PUBLIC_WEIGHT_SAVED_NOT_LOADED',path=str(target))
    except Exception as e:
        result.update(status='TECHNICAL_STOP_PARTIAL_PRESERVED',error=repr(e),path=str(partial))
    result.update(bytes_saved=count,sha256=digest.hexdigest(),elapsed_seconds=time.monotonic()-started)
    with receipt.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
