"""Read completed C64 from the stopped paired run. No quality labels or retry."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_ce64_runtime_v2 as R
from utils.c010_es_owned_process import bounded_json,file_binding,require,Identity


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-root',type=Path,required=True)
    a=parser.parse_args();folder=a.run_root.resolve(strict=True);root=folder/'actual_run'
    out=folder/'stopped_C_CPU_audit_v1';require(not out.exists(),'One closed-attempt C audit only')
    p=R.load(folder/'enabled_protocol_v2.json');R.sources(p)
    token=R.read(root/'owner_token_v1.json');life=R.read(root/'lifecycle_v1.json');receipt=R.read(root/'worker_owner_receipt_v1.json')
    require(not Identity(**token['owner']).alive() and life['resources_closed'] and not life['remaining_job_PIDs']
        and not receipt['kernel_job_remaining'] and not Identity(**receipt['child']).alive(),'Whole original worker/owner closed')
    worker=R.read(root/'generation_result_v1.json');C=R.read(root/'C/branch_result_v1.json');E=R.read(root/'E/branch_result_v1.json')
    require(worker['failure']==dict(type='RuntimeError',message='Dataset package must be fresh')
        and worker['branches']==dict(C=C),'Original failure and only completed C branch')
    require(C['status']=='OWN32_TO64_COMPLETE_NOT_QUALITY' and C['failure'] is None
        and len(C['snapshots'])==33 and len(C['gradient_traces'])==32 and len(C['quality_cases'])==16,'Completed C artifacts')
    require(E['restoration'] is None and not E['snapshots'] and not E['gradient_traces'] and not E['update_readouts']
        and not E['quality_cases'] and E['ES_training_label_reads']==0,'No restored E or E update artifacts')
    require((worker['fields'],worker['AD_attempts'],worker['AD_completed'],worker['updates'])==(51488,32,32,32)
        and worker['absolute_steps']==dict(C=64,E=32) and worker['pending_AD'] is worker['pending_update'] is None
        and worker['development_label_reads']==0,'Exact stopped accounting')
    bindings=[file_binding(root/n) for n in ('owner_token_v1.json','lifecycle_v1.json','worker_owner_receipt_v1.json','generation_result_v1.json','C/branch_result_v1.json','E/branch_result_v1.json')]
    bindings += [s['binding'] for s in C['snapshots']+C['gradient_traces']]
    bindings += [m[k] for m in C['quality_cases'] for k in ('arrays_binding','component_manifest_binding')]
    bindings += [file_binding(Path(__file__)),file_binding(folder/'enabled_protocol_v2.json'),
        file_binding(ROOT/'assets/e580_paired_recipe_methods_v1.py'),file_binding(ROOT/'utils/c010_es_bound_inputs.py')]
    for b in bindings:require(file_binding(b['path'])==b,'Selected stopped-run bindings')
    out.mkdir(exist_ok=False)
    bounded_json(out/'plan_v1.json',dict(status='CLOSED_ATTEMPT_C_ONLY_NUMERIC_AND_RAW_AUDIT',bindings=bindings,
        CPU_seconds=60,RSS_bytes=2<<30,development_label_parses=0,new_AD=0,new_optimizer_steps=0,new_sampling=0,
        paired_quality='NOT_EVALUATED',automatic_retry=False))
    os.environ['CUDA_VISIBLE_DEVICES']='-1';start=time.monotonic()
    import numpy as np
    import psutil
    import torch
    from utils.c010_ce64_score_v2 import audit_family,verify_capture
    torch.set_num_threads(1);torch.set_grad_enabled(False);peak=[0]
    def check():
        peak[0]=max(peak[0],psutil.Process().memory_info().rss)
        require(time.monotonic()-start<60 and peak[0]<2<<30,'Closed C audit60s/2GiB')
    audit=audit_family(p,root/'C','C',C,check)
    old_metrics=R.read(p['old_metrics']['C']['path'])['cases'];protections=[]
    for i,m in enumerate(C['quality_cases']):
        require(m['identity']==p['cases'][i]['identity'] and m['endpoint_update']==64
            and m['head_sha256']==C['snapshots'][-1]['head_sha256'],'Original fixed16 C64 identity')
        arrays,raw,protection=verify_capture(m,p['C32_cases'][i],old_metrics[i],np,check)
        require(raw['residual_sha256']==m['head_sha256'],'Actual C64 head capture')
        old=p['C32_cases'][i]['arrays_binding'];require(file_binding(old['path'])==old,'Saved C32 reference binding')
        with np.load(old['path'],allow_pickle=False) as prior:
            require(arrays['reference_committed'].dtype==prior['reference_committed'].dtype
                and arrays['reference_committed'].tobytes()==prior['reference_committed'].tobytes(),'Original E9 reference bytes unchanged')
        protections.append(dict(index=i,**protection))
    # Reproduce only the routing contract in a fresh CPU subprocess; no model,
    # parent checkpoint, tensor payload or package deletion is involved.
    code="from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves\nroute_dataset_leaves()\nprint('FIRST_ROUTE_OK',flush=True)\nroute_dataset_leaves()\n"
    routing=subprocess.run([sys.executable,'-B','-X','utf8','-c',code],cwd=ROOT,stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf8',timeout=10,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    require(routing.returncode!=0 and routing.stdout.strip()=='FIRST_ROUTE_OK'
        and 'RuntimeError: Dataset package must be fresh' in routing.stderr,'Exact one-process second-loader contract reproduced')
    require(not torch.cuda.is_initialized() and not torch.is_grad_enabled()
        and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),'CPU-only audit, no models/trainer')
    for b in bindings:require(file_binding(b['path'])==b,'Original producers and stopped-run data retained')
    check()
    result=dict(status='STOPPED_RUN_C64_ACTUAL_ADAM_AND_FIXED16_RAW_AUDIT_PASS_NOT_PAIRED_QUALITY',
        completed_real_run_C_new_updates=32,completed_real_run_E_new_updates=0,original_run_fields=51488,
        C_absolute_step=64,E_absolute_step=32,C_numeric_audit=audit,C_raw_capture_checks=protections,
        original_E9_reference_bytes_preserved=True,root_cause='One worker invokes fresh-only dataset routing twice across C/E loaders',
        second_route_CPU_reproduced=True,root_cause_not_a_model_quality_result=True,
        resources_closed=True,original_job_PIDs_remaining=[],new_AD=0,new_optimizer_steps=0,new_sampling=0,
        development_label_parses=0,paired_quality='NOT_EVALUATED',default_promotion=False,
        automatic_retry=False,queued_actions=[],CPU_seconds=time.monotonic()-start,peak_RSS_bytes=peak[0],
        bindings=[file_binding(out/'plan_v1.json'),file_binding(Path(__file__))])
    bounded_json(out/'result_v1.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('C_raw_capture_checks','bindings')},ensure_ascii=False))


if __name__=='__main__':main()
