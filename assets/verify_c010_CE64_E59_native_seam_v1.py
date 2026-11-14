"""One uncovered native begin/snapshot/close seam and prelabel rejection check.

Original parent loading and GPU availability are explicitly replaced by CPU
fixtures. The actual production ports constructor/begin/restore/snapshot/close
and scorer entry execute; no learning or model forward is performed.
"""
import copy
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_ce64_e59_resume_v1 as R
from utils.c010_es_owned_process import bounded_json,file_binding,require
OUT=ROOT/'logs/c010_CE64_E59_native_seam_CPU_20261027'


def main():
    os.environ['CUDA_VISIBLE_DEVICES']='-1';start=time.monotonic()
    require(not OUT.exists(),'One new native seam check');OUT.mkdir(exist_ok=False)
    p=R.load();R.sources(p);bindings=[file_binding(b['path']) for b in p['input_bindings']]
    import psutil
    import torch
    from utils import c010_ce64_e59_ports_v1 as ports
    from utils import c010_ce64_e59_score_v1 as scorer
    from utils import c010_es_bound_inputs as inputs
    from utils import c010_original_source_adapter as joined
    torch.set_num_threads(1)
    def check():
        require(time.monotonic()-start<60 and psutil.Process().memory_info().rss<2<<30,'CPU60s/2GiB bound')
    residual=torch.nn.Module()
    residual.layers=torch.nn.Sequential(torch.nn.Linear(512,64),torch.nn.SiLU(),torch.nn.Linear(64,24))
    fixture=SimpleNamespace(residual=residual,reference=torch.nn.Identity(),candidate=torch.nn.Identity(),device='cpu')
    calls=[]
    def parent(plan,**kwargs):
        calls.append(plan)
        require(plan==dict(common=dict(parent=p['parent']),source_bindings=p['parent_loader_source_bindings']),
            'Production begin passes exact native parent plan')
        return fixture
    folder=OUT/'native_ports';folder.mkdir();ledger=R.Ledger(p,check,lambda row:None)
    ledger.begin(p['tasks'][0])
    adapter=ports.RealPorts(p,dict(output_dir=str(OUT),worker_deadline=time.monotonic()+60),folder,check,lambda row:None,'E')
    state=dict(status='CPU_NATIVE_PORTS_SEAM_ONLY_NOT_TRAINING',failure=None,snapshots=[])
    with patch.object(inputs,'load_original_parents',parent),\
         patch.object(joined,'load_joined_training',return_value=([],dict(origin='CPU_STUB_NO_TRAINING_SOURCE_PAYLOAD'))),\
         patch.object(torch.cuda,'is_available',return_value=True),\
         patch.object(torch.cuda,'mem_get_info',return_value=(1<<40,1<<40)),\
         patch.object(psutil,'virtual_memory',return_value=SimpleNamespace(available=1<<40)),\
         patch.object(torch.optim.Adam,'step',side_effect=AssertionError('No optimizer update in seam check')):
        adapter.begin(ledger)
        require(len(calls)==1 and adapter.restoration['step']==59
            and adapter.restoration['absolute_steps']==[59.]*4 and len(adapter.hooks)==2,
            'Native begin reaches E59 restore and registers two field hooks')
        require(adapter.inputs.payload_reads==0 and ledger.fields==0 and ledger.updates==0,'No forward or labels')
        snapshot=adapter.snapshot(59);state['snapshots'].append(snapshot)
        bundle=torch.load(snapshot['binding']['path'],map_location='cpu',weights_only=True)
        R.validate_bundle(bundle,snapshot,p['optimizer'],step=59)
        source=torch.load(p['start_snapshots']['E']['binding']['path'],map_location='cpu',weights_only=True)
        for name,value in source['head'].items():require(torch.equal(bundle['head'][name],value),'Native snapshot exact E59 head')
        for i in range(4):
            for key in ('step','exp_avg','exp_avg_sq'):
                require(torch.equal(bundle['optimizer']['state'][i][key],source['optimizer']['state'][i][key]),
                    'Native snapshot preserves absolute count and moments')
        ledger.finish();adapter.close(state)
    require(adapter.e is adapter.optimizer is adapter.inputs is None and not adapter.hooks
        and not fixture.reference._forward_pre_hooks and not fixture.candidate._forward_pre_hooks,
        'Native close clears local objects and hooks')

    # Exercise the actual new scorer entry up to its newly adapted E audit.
    # All worker metadata below is explicitly a CPU fixture, never an execution
    # receipt. Real C numeric work is already accepted and is not repeated.
    token=dict(nonce='CPU_FIXTURE_NOT_A_REAL_SUFFIX_ATTEMPT')
    C=R.verify_carried_C(p)
    E=dict(state,family='E',snapshots=[snapshot],gradient_traces=[],quality_cases=[])
    worker=dict(schema='c010_CE64_E59_suffix_worker_v1',origin=ports.ORIGIN,
        failure=None,fields=62432,AD_completed=5,updates=5,pending_AD=None,pending_update=None,
        absolute_steps=dict(C=64,E=64),development_label_reads=0,protocol_sha256=R.digest(p),
        attempt_nonce=token['nonce'],branches=dict(C=C,E=E),E_parent_restore_calls=1,
        new_worker_identity=dict(pid=0,created=0),carried_C_branch_binding=p['carried_C']['branch_binding'],
        combined_completed_work=p['combined_completed_target'],
        prior_completed_work=dict(fields=51488,AD=32,updates=32,attempt_nonce=p['carried_C']['original_attempt_nonce']),
        prior_E_prefix=dict(confirmed_fields=129600,AD=27,updates=27,attempt_nonce=p['carried_E']['attempt_nonce'],
            audit_binding=p['carried_E']['audit_binding'],extra_interrupted_fields='UNKNOWN_NOT_INFERRED'))
    receipt=dict(return_code=0,failure=None,kernel_job_remaining=[],child=worker['new_worker_identity'])
    original_read=R.read;active=[worker];read_paths=[];audited=[];rejections=[]
    def fixture_read(path):
        path=Path(path)
        if path==OUT/'generation_result_v1.json':return active[0]
        if path==OUT/'worker_owner_receipt_v1.json':return receipt
        return original_read(path)
    actual_audit=scorer.audit_family
    def suffix_audit(plan,root,family,w,check):
        audited.append(family)
        if family=='C':return dict(origin='CPU_FIXTURE_REUSES_ALREADY_ACCEPTED_C_AUDIT')
        return actual_audit(plan,root,family,w,check)
    def forbidden_label(*args,**kwargs):raise AssertionError('Development label reader reached')
    with patch.object(R,'read',fixture_read),patch.object(R,'sources',lambda plan:None),\
         patch.object(scorer.Identity,'alive',return_value=False),\
         patch.object(scorer,'audit_family',suffix_audit),\
         patch.object(inputs,'BoundInputs',forbidden_label):
        bad=copy.deepcopy(worker);bad['prior_E_prefix']['updates']=32;active[0]=bad
        try:scorer.score(p,token,OUT,check)
        except ValueError as exc:
            require('Three separately attributed attempts' in str(exc) and not audited,'Wrong prefix rejected before audit/labels')
            rejections.append('relabel_old_27_updates_as_32')
        else:raise AssertionError('Relabeled old updates accepted')
        active[0]=worker
        try:scorer.score(p,token,OUT,check)
        except ValueError as exc:
            require('Exact resumed33 snapshots/32 gradients' in str(exc) and audited==['C','E'],
                'Actual E suffix reader rejects missing E60-to64 before labels')
            rejections.append('pretend_E59_snapshot_is_complete_E64_suffix')
        else:raise AssertionError('Missing actual suffix accepted')
    for b in bindings:require(file_binding(b['path'])==b,'Frozen producers and original artifacts unchanged')
    R.sources(p);check()
    require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),
        'No original parent/trainer/CUDA')
    require(not (OUT/'all32_prelabel_barrier_v1.json').exists() and not list(OUT.glob('label_*.json')),
        'No successful final barrier or label receipts fabricated')
    bounded_json(OUT/'result_v1.json',dict(status='NATIVE_E59_PORTS_CPU_SEAM_AND_SCORER_REJECTIONS_PASS_NOT_REAL_RUN',
        parent_loading='EXPLICIT_CPU_FIXTURE',startup_host_and_GPU_floors='STUBBED_NOT_VALIDATED',
        executed_native_methods=['constructor','begin','E59_restore','snapshot59','close','scorer_entry','E_suffix_audit_incomplete_rejection'],
        parent_loader_fixture_calls=len(calls),restoration=state['restoration'],snapshot=snapshot,
        local_hooks_removed=True,scorer_rejections=rejections,real_C_audit_repeated=False,
        actual_parent_models=0,actual_field_calls=0,actual_AD=0,actual_optimizer_steps=0,development_label_parses=0,
        full_valid_suffix_numeric_audit='NOT_RUN',complete_quality_scoring='NOT_RUN',quality='NOT_EVALUATED',
        execution_enabled=False,scope_created=False,automatic_retry=False,queued_actions=[],
        CPU_seconds=time.monotonic()-start,peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        bindings=[file_binding(Path(__file__)),file_binding(R.DEFAULT)]+bindings))
    print('NATIVE_E59_PORTS_AND_PRELABEL_REJECTIONS_PASS_NO_TRAINING')


if __name__=='__main__':main()
