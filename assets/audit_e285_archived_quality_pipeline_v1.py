"""CPU-only real archived E9 identity check of the proposed quality pipeline.

No synthetic model/callback, checkpoint deserialization, model init, GPU, or
new candidate generation. Equal actual E9 outputs must yield no improvement.
"""
from pathlib import Path
import importlib,importlib.abc,importlib.util,json,sys,types
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e285_precision_pair_v1 as p

def main():
    plan=p.load(p.NS+'/paired_proposal_v1.json')
    p.require(plan['status']=='CPU_PREPARED_EXPERIMENTAL_PAIR_NOT_RUNTIME_ADMITTED','Proposal remains non-executable')
    for b in plan['source_bindings']+plan['protected_bindings']:p.require(p.binding(b['path'])==b,'Frozen preparation input '+b['path'])
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np;import torch
    torch.set_num_threads(1);p.require(not torch.cuda.is_initialized(),'CPU review no CUDA')
    bound=p.load('logs/e284_original_two_fresh_branch_cold_reference_20261014/protocol_v1.json')
    paths={r['binding']['path']:r['binding'] for r in bound['sources']}
    leaves={}
    for package in ('utils','datasets'):
        p.require(package not in sys.modules,'Fresh source-bound real leaf namespace')
        module=types.ModuleType(package);module.__package__=package;module.__path__=[]
        module.__spec__=importlib.machinery.ModuleSpec(package,loader=None,is_package=True);sys.modules[package]=module
    for path in paths:
        if path.split('/')[0] in ('utils','datasets') and path.endswith('.py'):
            name=path[:-3].replace('/','.')
            if name.endswith('.__init__'):name=name[:-9]
            leaves[name]=path
    executed=[]
    class Loader(importlib.abc.Loader):
        def create_module(self,spec):return None
        def exec_module(self,module):
            path=leaves[module.__name__];p.require(p.binding(path)==paths[path],'Actual bound project leaf '+path)
            module.__file__=str(ROOT/path);exec(compile((ROOT/path).read_bytes(),module.__file__,'exec',dont_inherit=True),module.__dict__);executed.append(path)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,name,path=None,target=None):
            if name.split('.')[0] not in ('utils','datasets'):return None
            p.require(name in leaves and target is None,'Bound real leaf only')
            source=leaves[name]
            return importlib.util.spec_from_file_location(name,str(ROOT/source),loader=Loader(),submodule_search_locations=[] if source.endswith('/__init__.py') else None)
    sys.meta_path.insert(0,Finder())
    from utils.rollout_objectives import compute_rollout_objectives
    from assets.experimental_rollout_pair_quality_v1 import compare_case
    bank_binding=plan['arms'][0]['shared']['bank']
    with np.load(ROOT/bank_binding['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    rows=[];raw_bindings=[]
    for ns in ('logs/e284_original_two_fresh_branch_cold_reference_20261014','logs/e283_original_two_fresh_branch_self_reference_20261014_r2'):
        protocol=p.load(ns+'/protocol_v1.json');case=protocol['original_case'];name='worker_cold_result.json' if case['mode']=='cold_start' else 'worker_self_history_result.json';r=p.load(ns+'/'+name)
        b=r['raw_binding'];p.require(p.binding(b['path'])==b,'Actual original E9 raw archive unchanged');raw_bindings.append(b)
        metrics=[]
        with np.load(ROOT/b['path'],allow_pickle=False) as z:
            target=torch.from_numpy(z['true_target'].copy()).unsqueeze(0).double()
            for label in ('ordinary','combined'):
                extras={} if case['mode']=='cold_start' else dict(prediction_history=torch.from_numpy(z[label+'_history'].copy()),target_history=torch.from_numpy(z['true_history'].copy()).unsqueeze(0).double())
                result=compute_rollout_objectives(torch.from_numpy(z[label+'_commit'].copy()),target,unit_kind=case['mode'],dt=1/15,mean_axis_angle=bank['aa_mean'],std_axis_angle=bank['aa_std'],face_mean=bank['face_mean'],face_std=bank['face_std'],amplitude_block_frames=10,**extras)
                metrics.append(result['metrics'])
                p.require(result['support']==r['objective_support'],'Actual full original objective supports')
        comparison=compare_case(*metrics)
        p.require(comparison['status']=='NO_LOCAL_CONTINUITY_IMPROVEMENT' and comparison['regression_count']==comparison['continuity_improvements']==0 and all(row['difference']==0 for row in comparison['rows']),'Equal real E9 paths cannot become a quality success')
        rows.append(dict(case=case,comparison=comparison,raw_metrics=metrics[0]))
    p.require(not torch.cuda.is_initialized() and 'models' not in sys.modules,'CPU metrics only; no real/synthetic model or CUDA')
    quality_sources=[p.binding(x) for x in ('assets/experimental_rollout_pair_quality_v1.py','assets/audit_e285_archived_quality_pipeline_v1.py')]
    for x in quality_sources:compile((ROOT/x['path']).read_bytes(),x['path'],'exec')
    contract=dict(status='CPU_QUALITY_EVALUATOR_INITIAL_IDENTITY_ONLY',proposal_binding=p.binding(p.NS+'/paired_proposal_v1.json'),source_bindings=quality_sources,raw_bindings=raw_bindings,executed_project_leaves=[paths[x] for x in executed],quality_rule='Strict per-case Pareto screen in native metric units; zero decision tolerance. Absolute physical activity/range error to same GT, all region/group MSE and max adjacent angles protected. At least one derivative-MSE improvement required for local direction review. No quality or training promotion.',per_case_reports=rows,initial_identity_status='NO_LOCAL_CONTINUITY_IMPROVEMENT',candidate_outputs_generated=False,updated_candidate_evaluation=False,kernel_compile_only=True,kernel_real_runtime_executed=False,optimizer_updates=0,checkpoint_deserializations=0,model_initializations=0,GPU_initialized=False,independent_review=False,training_authorized=False,quality_admission='NOT_EVALUATED')
    for b in plan['source_bindings']+plan['protected_bindings']+quality_sources+raw_bindings:p.require(p.binding(b['path'])==b,'Final CPU preservation '+b['path'])
    rb=p.save('quality_pipeline_CPU_review_v1.json',contract)
    print(json.dumps(dict(status=contract['status'],binding=rb,profile_metrics=[r['comparison']['profile_metric_count'] for r in rows],initial_identity_status=contract['initial_identity_status']),ensure_ascii=False))

if __name__=='__main__':main()
