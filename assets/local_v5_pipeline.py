"""One-shot local admission pipeline. Fail closed; never restart or extend training."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from local_v5_pilot import ROOT,OUT,PILOT,SMOKE,code_fingerprint


def main():
    receipt=OUT/'local_pipeline_status.json'
    if receipt.exists():raise FileExistsError('Pipeline status exists; inspect rather than running twice')
    for name in (SMOKE,PILOT):
        if (ROOT/'checkpoints/beat'/name).exists():raise FileExistsError(name)
    fingerprint=code_fingerprint()
    status={'pid':os.getpid(),'name':PILOT,'code_sha256':fingerprint,
        'stage':'WAITING_FOR_VERIFIED_DOWNLOAD','started_at':time.strftime('%Y-%m-%dT%H:%M:%S'),
        'epochs_limit':5,'automatic_resume':False,'server_actions':False}
    def emit():
        status['updated_at']=time.strftime('%Y-%m-%dT%H:%M:%S')
        receipt.write_text(json.dumps(status,indent=2),encoding='utf-8')
        print(json.dumps(status),flush=True)
    emit()
    try:
        deadline=time.monotonic()+3600
        while not (OUT/'full_cache_download_complete.json').exists():
            if time.monotonic()>deadline:raise TimeoutError('Transfer not verified within one hour; no training started')
            progress=OUT/'full_cache_download_progress.json'
            if progress.exists() and time.time()-progress.stat().st_mtime>180:
                raise RuntimeError('Download progress stale; no training started')
            time.sleep(15)
        for stage in ('preflight','smoke','run'):
            if code_fingerprint()!=fingerprint:raise RuntimeError('Training code changed during admission; inspect before continuing')
            log=ROOT/'logs'/('local_v5_'+stage+'.log')
            log.parent.mkdir(exist_ok=True)
            if log.exists():raise FileExistsError('Stage log exists: '+str(log))
            status['stage']={'preflight':'FULL_CACHE_PREFLIGHT','smoke':'FULL_CACHE_SMOKE','run':'FIVE_EPOCH_PILOT'}[stage]
            status['log']=str(log)
            emit()
            with log.open('x',encoding='utf-8') as output:
                result=subprocess.run([sys.executable,'-u',str(ROOT/'assets/local_v5_pilot.py'),stage],
                    cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError(f'{stage} failed, code {result.returncode}; downstream stages not started')
        status['stage']='PILOT_PROCESS_FINISHED_PENDING_QUALITY_AUDIT'
        emit()
    except Exception as error:
        status['stage']='STOPPED_NEEDS_INSPECTION'
        status['error']=str(error)
        emit()
        raise


if __name__=='__main__':main()
