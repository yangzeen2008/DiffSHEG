"""New E59 restore/suffix seam only; no parent model, real AD or training."""
import argparse
import ast
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import c010_ce64_e59_resume_v1 as R
from utils.c010_es_owned_process import bounded_json,file_binding,require
OUT=ROOT/'logs/c010_CE64_E59_suffix_verification_CPU_20261027'


def child(folder,preloaded):
    from utils import c010_ce64_e59_ports_v1 as ports
    if preloaded:
        import types
        sys.modules['datasets']=types.ModuleType('datasets')
    p=R.load();root=Path(folder);root.mkdir(exist_ok=False);saved={};calls=[];routes=[]
    class SyntheticPorts:
        def __init__(self,p,token,root,check,event,family):
            require(family=='E','No C construction');calls.append(family)
            self.step=59;self.traces=[];self.quality_cases=[]
        def begin(self,ledger):
            from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
            route_dataset_leaves();routes.append(1);self.ledger=ledger
        def snapshot(self,step):
            require(step==self.step,'Absolute suffix counter')
            return dict(step=step,head_sha256=p['start_snapshots']['E']['head_sha256'] if step==59 else 'f'*64,Adam_empty=False)
        def pair(self,t,ledger):
            for _ in range(3200):ledger.field()
            if t['kind']=='endpoint_update':
                ledger.before_AD()
                for _ in range(1600):ledger.field()
                ledger.after_AD();self.traces.append(dict(step=t['step']))
            return dict(synthetic_value=0.),None
        def original_graphs(self,t):
            for _ in range(8):self.ledger.field()
            return dict(synthetic_value=0.),None
        def update(self,g,updated):self.step+=1;updated();return 0.
        def quality_capture(self,t,snapshot):
            require(snapshot['step']==64,'Final64 capture only')
            for _ in range(1600):self.ledger.field()
            self.quality_cases.append(dict(identity=t['case']['identity'],synthetic=True))
        def parents_unchanged(self):return True
        def close(self,state):state.update(gradient_traces=self.traces,quality_cases=self.quality_cases,ES_training_label_reads=9)
    with patch.object(ports,'RealPorts',SyntheticPorts),patch.object(ports,'ORIGIN','SYNTHETIC_CPU_SUFFIX_ONLY'),\
         patch.object(ports,'bounded_json',lambda path,value:saved.__setitem__(Path(path).name,value)):
        if preloaded:
            try:ports.generate(p,dict(nonce='SYNTHETIC'),root,lambda:None)
            except ValueError:
                require(not calls and not routes and not list(root.iterdir()),'Stale namespace rejected before ports/files')
                print(json.dumps(dict(status='STALE_PROCESS_REJECTED',actual_AD=0,actual_updates=0)));return
            raise AssertionError('Stale process accepted')
        ports.generate(p,dict(nonce='SYNTHETIC'),root,lambda:None)
    w=saved['generation_result_v1.json']
    require(calls==['E'] and routes==[1] and w['E_parent_restore_calls']==1
        and (w['fields'],w['AD_completed'],w['updates'])==(62432,5,5)
        and w['absolute_steps']==dict(C=64,E=64),'Native suffix scheduling with synthetic events')
    require([s['step'] for s in w['branches']['E']['snapshots']]==list(range(59,65))
        and [g['step'] for g in w['branches']['E']['gradient_traces']]==list(range(60,65))
        and w['prior_E_prefix']['extra_interrupted_fields']=='UNKNOWN_NOT_INFERRED'
        and not (root/'C').exists(),'Separate immutable prefix and C origins')
    print(json.dumps(dict(status='SYNTHETIC_SUFFIX_SCHEDULER_PASS',synthetic_fields=62432,
        synthetic_AD=5,synthetic_updates=5,parent_initializations_simulated=1,
        actual_parent_models=0,actual_AD=0,actual_updates=0,actual_sampling=0,development_label_parses=0)))


def main():
    os.environ['CUDA_VISIBLE_DEVICES']='-1';started=time.monotonic()
    require(not OUT.exists(),'Exclusive new suffix verification');OUT.mkdir(exist_ok=False)
    p=R.load();R.sources(p);before=[file_binding(b['path']) for b in p['input_bindings']]
    import psutil
    import torch
    torch.set_num_threads(1)
    def check():
        require(time.monotonic()-started<60 and psutil.Process().memory_info().rss<2<<30,'CPU60s/2GiB bound')
    def head():
        # Only a local small CPU parameter container; never load original parents.
        m=torch.nn.Module();m.layers=torch.nn.Sequential(torch.nn.Linear(512,64),torch.nn.SiLU(),torch.nn.Linear(64,24))
        return m
    restorations=[]
    with patch.object(torch.optim.Adam,'step',side_effect=AssertionError('Forbidden optimizer step')):
        for _ in range(2):
            h=head();o=p['optimizer'];opt=torch.optim.Adam(h.parameters(),lr=o['learning_rate'],betas=tuple(o['betas']),
                eps=o['eps'],weight_decay=o['weight_decay'],foreach=o['foreach'])
            r=R.restore_into(h,opt,p,'E',check)
            require(r['absolute_steps']==[59.]*4 and r['optimizer_steps_performed']==0,'All four Adam counters remain59')
            restorations.append(r)
    require(restorations[0]==restorations[1],'Two exclusive CPU E59 restore results equal')
    rejected=[]
    def reject(name,fn):
        try:fn()
        except (ValueError,KeyError,TypeError):rejected.append(name)
        else:raise AssertionError('Accepted invalid '+name)
    reject('disabled_before_scope',lambda:R.admit(p,None))
    enabled=copy.deepcopy(p)
    for k in R.FLAGS:enabled[k]=True
    reject('consumed_E32_scope',lambda:R.admit(enabled,file_binding(R.STOPPED/'single_E_recovery_scope_v1.json')))
    bad=copy.deepcopy(p);bad['start_snapshots']['E']=R.P.load(R.STOPPED/'enabled_protocol_v1.json')['start_snapshots']['E']
    h=head();opt=torch.optim.Adam(h.parameters(),lr=o['learning_rate'],betas=tuple(o['betas']),eps=o['eps'],weight_decay=o['weight_decay'],foreach=o['foreach'])
    reject('E32_checkpoint_as_E59',lambda:R.restore_into(h,opt,bad,'E',check))
    reject('C_model_restore',lambda:R.restore_into(h,opt,p,'C',check))
    reject('C_task',lambda:R.Ledger(p,check,lambda row:None).begin(dict(family='C')))
    ledger=R.Ledger(p,check,lambda row:None);ledger.fields=62432
    reject('field_cap',ledger.field);ledger.AD_attempts=5
    reject('sixth_AD',ledger.before_AD);ledger.updates=5
    reject('sixth_update',ledger.before_update)
    old=R.P.load(R.STOPPED/'enabled_protocol_v1.json')
    for t in p['tasks'][1:]:
        prior=old['tasks'][t['prior_E_task_index']]
        require({k:v for k,v in t.items() if k not in ('index','prior_E_task_index')}=={k:v for k,v in prior.items() if k!='index'},
            'All remaining seeds, source indices and cases unchanged')
    # Reuse the original formula/barrier code; only new-attempt ES count is9.
    marker='    # Entire32-capture barrier before the first development label.'
    oldscore=(ROOT/'utils/c010_ce64_recovery_score_v1.py').read_text('utf8')
    newscore=(ROOT/'utils/c010_ce64_e59_score_v1.py').read_text('utf8')
    region=lambda s:s[s.index(marker):s.index('    result=dict(')]
    require(region(newscore).replace("(8 if family=='C' else 9)","(8 if family=='C' else 36)")==region(oldscore),
        'All32 raw-before-label barrier, quality math and gates unchanged')
    # Native parent-begin body is literally reused; verify its restore global.
    from utils import c010_ce64_e59_ports_v1 as ports
    require(ports.RealPorts.begin.__globals__['R'] is R,'New E59 restore injected at actual native begin')
    children=[]
    for name,stale in [('fresh',False),('stale',True)]:
        args=[sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--child',str(OUT/name)]
        if stale:args.append('--preloaded')
        child_result=subprocess.run(args,cwd=ROOT,stdin=subprocess.DEVNULL,capture_output=True,text=True,encoding='utf8',timeout=30)
        (OUT/(name+'_stdout.txt')).write_text(child_result.stdout,encoding='utf8')
        (OUT/(name+'_stderr.txt')).write_text(child_result.stderr,encoding='utf8')
        require(child_result.returncode==0,'New suffix child: '+child_result.stderr[-1500:])
        children.append(json.loads(child_result.stdout.strip().splitlines()[-1]))
    for b in before:require(file_binding(b['path'])==b,'Original and frozen sources preserved')
    require(not torch.cuda.is_initialized() and not any(k.split('.')[0] in ('models','trainers') for k in sys.modules),
        'No original parent, trainer or CUDA')
    R.sources(p);check()
    bounded_json(OUT/'result_v1.json',dict(status='E59_FULL_ADAM_RESTORE_AND_SYNTHETIC_SUFFIX_PASS_NOT_REAL_RUN',
        restorations=restorations,rejections=rejected,children=children,fields_design_only=62432,
        updates_design_only=5,proposed_owner_seconds=7200,scope_created=False,flags={k:p[k] for k in R.FLAGS},
        original_quality_formulas_and_all32_barrier_unchanged=True,old_producers_and_artifacts_unchanged=True,
        actual_parent_models=0,actual_AD=0,actual_optimizer_steps=0,actual_sampling=0,development_label_parses=0,
        quality='NOT_EVALUATED',real_E60_to64_numeric_audit='NOT_RUN',automatic_retry=False,queued_actions=[],
        CPU_seconds=time.monotonic()-started,peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        bindings=[file_binding(R.DEFAULT)]+before+[file_binding(Path(__file__))]))
    print('E59_RESTORE_AND_SYNTHETIC_SUFFIX_PASS_NO_TRAINING')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--child',type=Path);parser.add_argument('--preloaded',action='store_true')
    a=parser.parse_args()
    if a.child:child(a.child,a.preloaded)
    else:main()
