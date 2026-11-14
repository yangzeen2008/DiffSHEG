# -*- coding: utf-8 -*-
"""CPU audit of the prepared two-update ablation; never starts its worker."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import experimental_rollout_reconstruction_executor_e289_v1 as p
from assets.experimental_rollout_component_recipe_e289_v1 import coefficients
from assets.audit_e277_original_double_cfm_preflight_r3 import not_live

def main():
    p.namespace('trial');p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    prep='logs/e289_reconstruction_preparation_20261014';review=json.loads((ROOT/prep/'CPU_output_objective_review_v1.json').read_bytes());plan=protocol['plan']
    for row in protocol['sources']+protocol['protected']+protocol['materials']:p.verify(dict(binding=row['binding'],identity=row['identity']))
    p.require(protocol['owner_seconds']==1200 and protocol['worker_seconds']==1080 and protocol['watchdog_seconds']==1105 and protocol['host_rss_bytes']==8<<30 and protocol['cuda_allocated_bytes']==6<<30 and protocol['field_cap']==7002 and protocol['optimizer_updates']==2 and protocol['weight_archive_bytes']==3*(1<<29),'Complete exact existing wall/resource limits and reduced update scope')
    arm=plan['arms'][0];p.require(len(plan['arms'])==1 and arm['name']=='original_plus_rollout_reconstruction' and tuple(arm['rollout_coefficients'])==coefficients(arm['name']) and arm['shared']['max_updates']==2,'Only reconstruction-only new arm, exact2×0.125')
    p.require(protocol['expected_saved_step']==1510 and arm['shared']['learning_rate']==.0002 and arm['shared']['gradient_clip_norm']==.5 and not arm['shared']['postprocessing'],'Original saved Adam/LR/clip/no postprocessing')
    w=plan['work'];p.require(w['initial_field_calls']+w['update_field_calls']+w['final_field_calls']==w['complete_field_calls']==7002 and w['parameter_VJPs']==4,'Full initial/real update/final call ledger')
    p.require(review['status']=='PASS_REAL_OUTPUT_COMPONENT_SELECTION_CPU_ONLY' and review['output_VJPs']==18 and review['new_model_parameter_VJPs']==0 and not review['CUDA_initialized'],'CPU-output evidence not promoted to full model gradient')
    p.require(plan['archived_raw_binding']==protocol['plan']['archived_raw_binding'] and plan['historical_groups_NOT_rerun'] and not plan['execution_ready'] and not plan['training_authorized'],'Historical references and pending explicit start preserved')
    p.require(not any((p.OUT/name).exists() for name in ('run_consumed_v1.json','request_v1.json','worker_result_v1.json','actual_outcome_v1.json')),'No trial/worker launched or consumed')
    old=json.loads((ROOT/'logs/e286_local_pair_trial_20261014_r3/worker_result_v1.json').read_bytes());exit_observation=not_live(old)
    tree=ast.parse((ROOT/p.SOURCE).read_bytes());functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    main=functions['main'];cli=[ast.literal_eval(x.comparators[0]) for x in ast.walk(main) if isinstance(x,ast.Compare) and isinstance(x.left,ast.Name) and x.left.id=='args' and len(x.comparators)==1 and isinstance(x.comparators[0],ast.List)]
    p.require(cli==[['--prepare-trial'],['--start-trial']],'No automatic validation/start CLI; separately explicit command')
    # Before trial consumption the same established fresh resource check is called.
    run=functions['run'];calls=[x.value.func.id for x in run.body if isinstance(x,ast.Expr) and isinstance(x.value,ast.Call) and isinstance(x.value.func,ast.Name)]
    p.require('fresh_resource_preflight' in calls and any(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='cleanup_original' for x in ast.walk(run)),'Fresh physical resources before consumption and retained real native cleanup')
    p.require('torch' not in sys.modules,'Stdlib scope review does not import Torch')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    p.require(p.snapshot(review['cotangent_binding']['path'])['binding']==review['cotangent_binding'],'Frozen actual output cotangents')
    with np.load(ROOT/review['cotangent_binding']['path'],allow_pickle=False) as z:
        keys=set(z.files);expected={stage+'_'+mode+'_'+kind for stage in ('initial','original_only','original_plus_rollout') for mode in ('cold_start','self_history') for kind in ('reconstruction','full8')}
        p.require(keys==expected,'All12 real output cotangent arrays')
        total=0
        for key in keys:
            a=z[key];p.require(a.dtype==np.float64 and a.shape==(1,60 if '_cold_start_' in key else 40,192) and np.isfinite(a).all(),'Full finite native output cotangent');total+=a.size
    p.require(total==115200 and 'torch' not in sys.modules and 'models' not in sys.modules,'All115200 output cotangent values; no model')
    report=dict(status='PASS_PREPARED_TWO_UPDATE_RECONSTRUCTION_ABLATION_CPU_AUDIT',source_binding=p.snapshot('assets/audit_e289_reconstruction_preparation_v1.py')['binding'],prepared_protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],proposal_binding=p.snapshot(prep+'/proposal_v1.json')['binding'],CPU_objective_review_binding=p.snapshot(prep+'/CPU_output_objective_review_v1.json')['binding'],cotangent_binding=review['cotangent_binding'],complete_actual_output_cotangent_values=total,expected_field_calls=7002,expected_parameter_VJPs=4,maximum_new_updates=2,maximum_owner_seconds=1200,old_actual_updates=4,new_actual_updates=0,new_worker_launched=False,trial_consumed=False,model_parameter_VJP_executed=False,model_loaded=False,GPU_queries_this_audit=0,old_worker_exit_observation=exit_observation,historical_reference_NOT_contemporaneous=True,historical_ambient_RNG_NOT_restorable=True,new_trial_authorized=False,quality='NOT_EVALUATED',independent_review=False)
    with (ROOT/prep/'prepared_protocol_CPU_audit_v1.json').open('x',encoding='utf8') as f:json.dump(report,f,sort_keys=True,separators=(',',':'));f.write('\n')
    print(json.dumps(dict(status=report['status'],binding=p.snapshot(prep+'/prepared_protocol_CPU_audit_v1.json')['binding'])))

if __name__=='__main__':main()
