"""Real-filesystem guard throughput at stopped/full-run file counts; no model.

Two ordinary threads emulate owner requests and the worker's actual .25s outer
cadence. Job membership is a declared fixture containing this real process;
this is not a kernel-Job lifecycle test or an estimate of GPU train throughput.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import os
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_W32_resource_adapter_v4 as C
from utils.c010_completed_sample_guard_v1 import CompletedSampleGuard
from utils.c010_ce_live_outputs import LiveResourceGuard,live_output_sizes
from utils.c010_es_owned_process import bounded_json,file_binding,require

OLD=ROOT/'logs/c010_W32_plus512_real_20261025T163112Z/stopped_handoff_v1.json'


def make_fixture(root,count):
    root.mkdir(exist_ok=False);sub=root/'fresh_symmetric_whitened';sub.mkdir()
    bounded_json(root/'SYNTHETIC_RESOURCE_VOLUME_ONLY.json',dict(schema='c010_resource_file_count_fixture_v1',files=count,model_payload=False,quality_eligible=False))
    for i in range(count-1):
        parent=sub if i%9 in (0,1) else root
        name=f'fixture_{i:06d}'+('.npz' if i%9==0 else '.pt' if i%9==1 else '.json')
        with (parent/name).open('xb') as f:f.write(b'EXPLICIT_RESOURCE_METADATA_FIXTURE_NO_MODEL_OR_LABEL_PAYLOAD\n')
    require(sum(1 for p in root.rglob('*') if p.is_file())==count,'Exact synthetic volume')
    return dict(path=str(root.resolve()),files=count,total_bytes=live_output_sizes(root)[0],model_payload=False)


def pair(root,policy,seconds,overall_check):
    import psutil
    from utils.c010_es_owned_process import Identity
    token=dict(owner=asdict(Identity.observe(os.getpid())),output_dir=str(root),worker_deadline=time.monotonic()+120,limits=C.BASE.load()['limits'])
    class ProcessMembershipFixture:
        def members(self):return {os.getpid()}
    barrier=threading.Barrier(2);roles={}
    def role(name):
        guard=(LiveResourceGuard if policy=='legacy' else CompletedSampleGuard)(token,ProcessMembershipFixture())
        barrier.wait(timeout=10);started=time.monotonic();deadline=started+seconds;last=-float('inf');calls=0;spent=0.;ticks=0
        while time.monotonic()<deadline:
            overall_check();now=time.monotonic()
            if name=='owner' or now-last>=.25:
                before=time.perf_counter();guard.sample();spent+=time.perf_counter()-before;calls+=1
                last=now if policy=='legacy' else time.monotonic()
            ticks+=1;time.sleep(.1 if name=='owner' else .001)
        elapsed=time.monotonic()-started
        return dict(role=name,requested_samples=calls,full_samples=calls if policy=='legacy' else guard.full_sample_count,
            resource_sample_wall_seconds=spent,useful_loop_ticks=ticks,elapsed_seconds=elapsed,ticks_per_second=ticks/elapsed,peak_process_RSS_bytes=guard.peak_RSS)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures={name:executor.submit(role,name) for name in ('owner','worker')}
        roles={name:f.result() for name,f in futures.items()}
    return dict(policy=policy,roles=roles,full_scans=sum(v['full_samples'] for v in roles.values()),
        summed_sampler_wall_seconds=sum(v['resource_sample_wall_seconds'] for v in roles.values()),
        worker_ticks_per_second=roles['worker']['ticks_per_second'],process_membership_is_fixture=True)


def run(out):
    started=time.monotonic();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    import psutil
    proc=psutil.Process();peak=[0]
    def check():
        peak[0]=max(peak[0],proc.memory_info().rss)
        require(time.monotonic()-started<120 and peak[0]<1<<30 and not (out/'STOP').exists(),'CPU filesystem benchmark120s/1GiB/STOP')
    old=C.read(OLD)
    for b in old['bindings']:require(file_binding(b['path'])==b,'Stopped evidence unchanged')
    p=C.load();require(not any(p[k] for k in C.FLAGS),'No training admission')
    counts=(old['post_stop_scan_file_count'],4654)
    fixtures=[make_fixture(out/f'volume_{count}',count) for count in counts];results=[]
    for fixture in fixtures:
        root=Path(fixture['path']);check();live_output_sizes(root)
        for order in (('legacy','paced'),('paced','legacy')):
            for policy in order:
                check();r=pair(root,policy,2.,check);r.update(files=fixture['files'],pair_order=list(order));results.append(r)
                bounded_json(out/f'phase_{len(results):02d}.json',r)
    summaries=[]
    for n in counts:
        own=[x for x in results if x['files']==n]
        rows={policy:[x for x in own if x['policy']==policy] for policy in ('legacy','paced')}
        speed={k:sum(x['worker_ticks_per_second'] for x in v)/len(v) for k,v in rows.items()}
        scans={k:sum(x['full_scans'] for x in v)/len(v) for k,v in rows.items()}
        wall={k:sum(x['summed_sampler_wall_seconds'] for x in v)/len(v) for k,v in rows.items()}
        summaries.append(dict(files=n,worker_loop_ticks_per_second=speed,mean_full_scans=scans,mean_summed_sampler_wall_seconds=wall,
            worker_loop_ratio_paced_over_legacy=speed['paced']/max(speed['legacy'],1e-30)))
    check();C.sources(p)
    require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No model/framework')
    report=dict(schema='c010_real_filesystem_resource_cadence_v1',status='FILESYSTEM_CADENCE_MEASURED_NOT_GPU_OR_TRAIN_THROUGHPUT',
        fixtures=fixtures,results=results,summaries=summaries,CPU_wall_seconds=time.monotonic()-started,peak_RSS_bytes=peak[0],
        full_volume_count_basis='528 task starts+528 fields-done+512 VJP-start+512 VJP-done+512 update-start+512 update-return+513 snapshot journals+513 PT+512 gradient NPZ+12 other files =4654',
        actual_parent_fields=0,AD=0,updates=0,optimizer_instances=0,label_payload_reads=0,kernel_Job_lifecycle_not_retested=True,child_processes=0,
        no_training_retry=True,GPU_throughput_estimated=False,queued_actions=[],
        bindings=[file_binding(OLD),file_binding(C.DEFAULT),file_binding(__file__),file_binding(ROOT/'utils/c010_completed_sample_guard_v1.py')])
    bounded_json(out/'measurement_v1.json',report);print(dict(status=report['status'],summaries=summaries,seconds=report['CPU_wall_seconds']))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);a=parser.parse_args();run(a.out)
