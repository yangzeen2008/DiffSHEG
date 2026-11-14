"""New restore path on two CPU copies; no optimizer step, AD or E9 model."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_ce64_runtime_v1 as R
from utils.c010_es_owned_process import bounded_json,file_binding,require


def main():
    start=time.monotonic();out=R.DEFAULT.parent/'restore_and_ledger_CPU_v1';require(not out.exists(),'Exclusive new resume checks')
    p=R.load();R.sources(p);require(not any(p[k] for k in R.FLAGS),'No actual execution authorization')
    import torch
    from utils.c010_arm_dual_executor import ArmVelocityResidual
    heads={};optimizers={};receipts={};bundles={};optimizer_steps=[0]
    for family in ('C','E'):
        head=ArmVelocityResidual(512);o=p['optimizer']
        opt=torch.optim.Adam(head.parameters(),lr=o['learning_rate'],betas=tuple(o['betas']),eps=o['eps'],weight_decay=o['weight_decay'],foreach=o['foreach'])
        handle=opt.register_step_pre_hook(lambda *_:optimizer_steps.__setitem__(0,optimizer_steps[0]+1))
        receipt=R.restore_into(head,opt,p,family);handle.remove()
        heads[family]=head;optimizers[family]=opt;receipts[family]=receipt
        snapshot=p['start_snapshots'][family]
        bundles[family]=torch.load(snapshot['binding']['path'],map_location='cpu',weights_only=True)
        require(all(float(s['step'])==32 for s in opt.state.values()) and all(x.grad is None for x in head.parameters()),'CPU exact own32, no new gradient or step')
    def pointers(obj):return {v.untyped_storage().data_ptr() for v in obj if v.numel()}
    require(not pointers(heads['C'].parameters()) & pointers(heads['E'].parameters()),'No cross-family parameter storage')
    require(not pointers([v for s in optimizers['C'].state.values() for v in s.values()]) &
                pointers([v for s in optimizers['E'].state.values() for v in s.values()]),'No cross-family optimizer storage')
    rejections=[]
    for name,bundle,expected in [('swapped_family',bundles['E'],p['start_snapshots']['C']),
        ('absolute_step_reset',dict(bundles['C'],step=0),p['start_snapshots']['C']),
        ('empty_Adam',dict(bundles['C'],optimizer=dict(bundles['C']['optimizer'],state={})),p['start_snapshots']['C'])]:
        try:R.validate_bundle(bundle,expected,p['optimizer'],step=32)
        except ValueError:rejections.append(name)
        else:raise ValueError('Failed to reject '+name)
    modified=copy.deepcopy(bundles['C']);modified['optimizer']['param_groups'][0]['lr']*=2
    try:R.validate_bundle(modified,p['start_snapshots']['C'],p['optimizer'],step=32)
    except ValueError:rejections.append('changed_LR')
    else:raise ValueError('Changed LR accepted')
    events=[0];ledger=R.Ledger(p,lambda:None,lambda r:events.__setitem__(0,events[0]+1))
    for t in p['tasks']:
        ledger.begin(t)
        if t['kind'] in ('original_update','endpoint_update'):
            before=8 if t['kind']=='original_update' else 3200
            for _ in range(before):ledger.field()
            ledger.before_AD()
            for _ in range(t['field_cap']-before):ledger.field()
            ledger.after_AD();ledger.before_update();ledger.updated()
        else:
            for _ in range(t['field_cap']):ledger.field()
        ledger.finish()
    require((ledger.fields,ledger.AD_completed,ledger.updates)==(243520,64,64) and ledger.absolute==dict(C=64,E=64),'New paired absolute-step/cap ledger, synthetic events only')
    bad=R.Ledger(p,lambda:None,lambda r:None);bad.fields=243520;bad.active=dict(field_cap=300000)
    try:bad.field()
    except ValueError:rejections.append('shared_field_overrun')
    else:raise ValueError('Shared overrun accepted')
    # A missing explicit scope must not even be read when default flags are off.
    target=R.DEFAULT.parent/'must_not_be_created'
    command=[sys.executable,'-B','-X','utf8',str(ROOT/'assets/run_c010_CE64_owned_v1.py'),'--run','--out',str(target),'--scope',str(target/'nonexistent_scope.json')]
    child=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf8',timeout=15)
    require(child.returncode!=0 and 'CE64 disabled before reading launch scope or creating output' in child.stderr and not target.exists(),'Default rejects before output/scope/parents/optimizer')
    rejections.append('default_run_before_scope_and_output')
    require(optimizer_steps[0]==0 and not torch.cuda.is_initialized() and not any(k.startswith(('models.','trainers.')) for k in sys.modules),'No optimizer step, CUDA, E9 model or trainer')
    for family,opt in optimizers.items():
        require(all(float(s['step'])==32 for s in opt.state.values()),'Ledger simulation did not touch real CPU Adam')
        require(all(x.grad is None for x in heads[family].parameters()),'No AD occurred')
    R.sources(p);out.mkdir(exist_ok=False)
    result=dict(status='NEW_CE64_CPU_RESTORE_AND_LEDGER_PASS_NOT_REAL_RUNTIME_OR_QUALITY',restorations=receipts,
        small_CPU_heads=2,CPU_Adam_instances=2,snapshot_payloads_loaded=2,rejected_cases=rejections,
        synthetic_ledger_fields=243520,synthetic_AD_events=64,synthetic_update_events=64,
        actual_E9_fields=0,actual_AD=0,actual_optimizer_steps=optimizer_steps[0],CUDA_initialized=False,
        actual_absolute_Adam_steps={'C':[float(s['step']) for s in optimizers['C'].state.values()],'E':[float(s['step']) for s in optimizers['E'].state.values()]},
        CPU_seconds=time.monotonic()-start,execution_enabled=False,training_authorized=False,queued_actions=[],
        bindings=[file_binding(Path(__file__)),file_binding(R.DEFAULT)]+[p['start_snapshots'][f]['binding'] for f in ('C','E')])
    bounded_json(out/'result_v1.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('bindings','restorations')},ensure_ascii=False))


if __name__=='__main__':main()
