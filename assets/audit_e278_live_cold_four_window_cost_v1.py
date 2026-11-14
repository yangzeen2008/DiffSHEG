# -*- coding: utf-8 -*-
"""CPU real-objective/raw metric author review; no eight-component parameter oracle."""
from pathlib import Path
import importlib,importlib.abc,importlib.util,json,math,sys,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e278_live_cold_four_window_cost_v1 as p
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live


def main():
    source=p.snapshot('assets/audit_e278_live_cold_four_window_cost_v1.py');protocol=p.load('protocol_v1.json');o=p.load('actual_outcome_v1.json');r=p.load('worker_cold_result.json')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    p.require(o['status']=='PASS_ONE_REAL_FULL_COLD_LIVE_COST' and not o['errors'] and len(o['results'])==1 and r['status']=='PASS_REAL_LIVE_COLD_FOUR_WINDOW_COST','Actual full live cost computation complete')
    parent=o['results'][0];c=o['owned_cleanup']
    p.require(c['job_empty'] and c['job_close']['closed'] and not c['failure_facts'] and parent['parent_popen_close']['physical_handle_closed'] and parent['parent_popen_close']['primary_failure'] is None,'Original native resources empty and physically closed')
    exit_observation=not_live(r)
    p.require(r['state_hash_before']==r['state_hash_after']==protocol['derived_float64_encoder_sha256'] and r['roundtrip_encoder_hash']==p.ENCODER and r['all_original_state_and_RNG_modes_restored'],'Actual full double/source state and mode/RNG restored')
    p.require(p.snapshot(r['raw_binding']['path'])['binding']==r['raw_binding'],'Complete actual raw array identity')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU author review no CUDA')
    # Real project leaf loading without side-effectful package initializers.
    rows={x['binding']['path']:x for x in protocol['sources']};leaves={}
    for package in ('models','datasets','utils','trainers'):
        p.require(package not in sys.modules,'Fresh real project namespace');module=types.ModuleType(package);module.__path__=[];module.__package__=package
        module.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=module
    for path in rows:
        if path.split('/')[0] in ('models','datasets','utils','trainers') and path.endswith('.py'):
            name=path[:-3].replace('/','.')
            if name.endswith('.__init__'):name=name[:-9]
            leaves[name]=path
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,module):
            path=leaves[module.__name__];p.verify(rows[path]);module.__file__=str(ROOT/path)
            exec(compile((ROOT/path).read_bytes(),module.__file__,'exec',dont_inherit=True),module.__dict__)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('models','datasets','utils','trainers'):return None
            p.require(name in leaves and target is None,'Bound actual leaves only');source=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/source),loader=Loader(),submodule_search_locations=[] if source.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import compute_rollout_objectives,COMPONENTS
    material={x['role']:x['binding']['path'] for x in protocol['materials']}
    with np.load(ROOT/material['bank'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    with np.load(ROOT/r['raw_binding']['path'],allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    p.require(set(arrays)=={'ordinary_full_commit','checkpoint_full_commit','joint_gradient_samples','true_target','trace_ordinary','trace_checkpoint','trace_joint_backward'} and all(np.isfinite(v).all() for v in arrays.values()),'All7 raw finite arrays complete')
    a,b=arrays['ordinary_full_commit'],arrays['checkpoint_full_commit']
    p.require(a.dtype==b.dtype==np.float64 and a.shape==b.shape==(1,60,192) and a.tobytes()==b.tobytes(),'Full real60 ordinary/checkpoint byte identity')
    p.require(arrays['true_target'].dtype==np.float32 and np.array_equal(arrays['true_target'],bank['gt_normalized'][0,:60]),'All actual true target identity')
    result=compute_rollout_objectives(torch.from_numpy(b),torch.from_numpy(arrays['true_target']).unsqueeze(0).double(),unit_kind='cold_start',dt=1/15,
        mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'],amplitude_block_frames=10)
    scalar_review=[]
    for name in COMPONENTS:
        cpu=float(result['losses'][name]);actual=r['losses'][name]
        p.require(np.isclose(cpu,actual,rtol=1e-10,atol=1e-6),'Actual full GPU/CPU scalar contract: '+name)
        scalar_review.append(dict(component=name,CPU=cpu,GPU=actual,abs_diff=abs(cpu-actual)))
    p.require(result['support']==r['objective_support'],'All full/seam/interior original objective endpoints/counts')
    p.require(np.isclose(sum(r['losses'][name]*.125 for name in COMPONENTS),r['joint_loss'],rtol=1e-15,atol=1e-10),'Original fixed0.125 live scalar summation')
    for key in ('trace_ordinary','trace_checkpoint','trace_joint_backward'):p.require(arrays[key].shape==(800,) and arrays[key].dtype==np.float32,'All800 real model times per stage')
    p.require(np.array_equal(arrays['trace_ordinary'],arrays['trace_checkpoint']) and np.array_equal(arrays['trace_joint_backward'],arrays['trace_checkpoint'][::-1]),'Complete paired schedule and actual reverse replay')
    p.require(len(r['records'])==3 and all(x['actual_counts']==dict(joint=800,audio=800,expression=800,gesture=800) for x in r['records']),'Actual full stage call counts')
    p.require(r['actual_counts']==dict(joint=2400,audio=2400,expression=2400,gesture=2400),'All actual2400 field/module calls')
    metrics=r['per_parameter_metrics'];layout=r['sample_layout'];p.require(len(metrics)==len(layout)==len({x['name'] for x in metrics})==552,'Full parameter/name/sample coverage')
    offset=total=nonzero=0;norm=0.
    for m,l in zip(metrics,layout):
        n=int(np.prod(m['shape']));inds=sorted(set(k*(n-1)//7 for k in range(8)))
        p.require(l==dict(name=m['name'],start=offset,count=len(inds),indices=inds) and m['coordinates']==n and not m['gradient_None'],'Actual fixed coordinates and full metric coverage')
        p.require(0<=m['nonzero']<=n and math.isfinite(m['L2']) and m['L2']>=0 and math.isfinite(m['max_abs']) and m['max_abs']>=0,'Finite actual gradient metrics')
        sample=arrays['joint_gradient_samples'][offset:offset+len(inds)];p.require(len(sample)==len(inds) and float(np.abs(sample).max())<=m['max_abs'],'All fixed raw gradient samples consistent with full metric')
        if m['nonzero']==0:p.require(not np.count_nonzero(sample) and m['L2']==0 and m['max_abs']==0,'Zero gradient metrics/samples')
        total+=n;offset+=len(inds);nonzero+=m['nonzero']>0;norm+=m['L2']**2
    p.require(total==r['parameter_coordinates']==156042224 and nonzero==r['nonzero_parameter_tensors'] and norm**.5==r['total_gradient_L2'],'Complete coordinate/norm aggregates reproduced')
    p.require(arrays['joint_gradient_samples'].shape==(offset,) and arrays['joint_gradient_samples'].dtype==np.float64 and offset==4416,'All actual4416 full parameter sample values')
    p.require(r['generated_new_true_full_unit'] and r['all8_live_losses_evaluated'] and r['full_live_history_gradients_required_and_present'] and r['weighted_vs8_parameter_reference_NOT_EVALUATED'],'Fresh full live unit; no eight-component equivalence promotion')
    p.require(not torch.cuda.is_initialized(),'Review stayed CPU only')
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    review=dict(status='AUTHOR_REVIEW_PASS_REAL_FULL_COLD_LIVE_COST',independent_review=False,source_binding=source['binding'],
        actual_outcome_binding=p.snapshot(p.NS+'/actual_outcome_v1.json')['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        raw_array_count=7,CPU_actual_full_objective_recompute=scalar_review,full_parameter_metric_rows=552,full_parameter_coordinates=total,
        fixed_raw_gradient_values=4416,gradient_total_L2=norm**.5,nonzero_parameters=nonzero,worker_exit_observation=exit_observation,
        review_scope='Real complete60 input/scalars/support independently reconstructed on CPU; complete gradient metrics and fixed raw samples, full156M raw parameter map not exported or independently recomputed',
        original_full_four_window_gate='0/2 unchanged',weighted_vs8_parameter_reference_NOT_EVALUATED=True,optimizer_updates=0,training_authorized=False,quality='NOT_EVALUATED')
    print(json.dumps(dict(status=review['status'],binding=p.save('author_review_v1.json',review)),ensure_ascii=False))


if __name__=='__main__':main()
