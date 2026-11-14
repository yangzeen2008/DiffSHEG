"""New cadence/fast-stop checks only; no model, GPU, optimization or child."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_completed_sample_guard_v1 import CompletedSampleGuard
from utils.c010_ce_live_outputs import LiveResourceGuard
from utils.c010_es_owned_process import Identity,bounded_json,file_binding,require
from utils import c010_W32_resource_adapter_v4 as C
from assets import run_c010_W32_resource_adapter_v4 as R


def checks():
    out=ROOT/'logs/c010_completed_sample_guard_CPU_20261026';out.mkdir(exist_ok=False);rows=[]
    def reject(name,fn):
        try:fn()
        except ValueError:rows.append(dict(name=name,rejected=True));return
        raise AssertionError('Expected rejection: '+name)
    now=[0.];calls=[0];alive=[True];failed=[False]
    token=dict(owner=dict(pid=0,created=0),output_dir=str(out),worker_deadline=1000.)
    def full(self,kind):
        calls[0]+=1;now[0]+=.3
        if failed[0]:raise ValueError('Synthetic output/RSS failure')
        return dict(ordinal=calls[0])
    with patch.object(Identity,'alive',lambda self:alive[0]),patch.object(LiveResourceGuard,'sample',full):
        guard=CompletedSampleGuard(token,SimpleNamespace(),clock=lambda:now[0])
        require(guard.sample()==dict(ordinal=1),'First sample always full')
        for _ in range(10):now[0]+=.01;require(guard.sample()==dict(ordinal=1),'No immediate feedback scan')
        require(calls[0]==1 and guard.next_full_sample==.55,'Cooldown starts at completion, not start')
        rows.append(dict(name='slow_full_scan_does_not_retrigger_every_fast_call',passed=True))
        require(guard.sample(force=True)==dict(ordinal=2) and calls[0]==2,'Forced phase-boundary sample')
        rows.append(dict(name='force_fresh_full_sample_available',passed=True))
        (out/'STOP').touch();reject('STOP_never_cached',guard.sample);(out/'STOP').unlink()
        alive[0]=False;reject('owner_identity_never_cached',guard.sample);alive[0]=True
        token['worker_deadline']=now[0];reject('absolute_deadline_never_cached',guard.sample);token['worker_deadline']=1000.
        failed[0]=True;reject('full_resource_failure_propagates',lambda:guard.sample(force=True));require(guard.full_sample_count==2,'Failed full sample not accepted');failed[0]=False
    p=C.build(out/'disabled_fixture_protocol.json');bounded_json(p['protocol_file'],p)
    require(C.load(p['protocol_file'])==p and C.BASE.load(p['protocol_file'])==p,'Exact new adapter and unchanged v3 provenance loader')
    rows.append(dict(name='adapter_explicit_and_v3_science_provenance_compatible',passed=True))
    with patch.object(R,'owned_pair',create=True,side_effect=AssertionError('No launch')):
        reject('new_adapter_disabled_before_launch',lambda:R.run(p,out/'must_not_exist',None))
    require('torch' not in sys.modules and not (out/'must_not_exist').exists(),'No tensors or child launch')
    report=dict(schema='c010_completed_sample_guard_CPU_v1',status='NEW_RESOURCE_CADENCE_AND_DISABLED_ADAPTER_PASS_NOT_GPU_THROUGHPUT_VALIDATION',checks=rows,check_count=len(rows),
        synthetic_full_sample_duration_seconds=.3,minimum_gap_after_completed_sample_seconds=.25,
        actual_parent_fields=0,actual_updates=0,AD=0,labels=0,child_processes=0,old_suites_rerun=False,
        real_training_retry_started=False,full512_within_original_time_not_demonstrated=True,
        bindings=[file_binding(ROOT/x) for x in ('utils/c010_completed_sample_guard_v1.py','utils/c010_W32_resource_adapter_v4.py','assets/run_c010_W32_resource_adapter_v4.py','assets/verify_c010_completed_sample_guard_v1.py')])
    bounded_json(out/'CPU_check_v1.json',report);print(dict(status=report['status'],checks=len(rows),actual_fields=0,updates=0))


if __name__=='__main__':checks()
