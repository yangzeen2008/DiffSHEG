"""Close the completed evaluation and summarize existing scores only.

No model imports, new measurements, scoring reruns, training or default change.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PREP=ROOT/'logs/c010_saved_endpoint_evaluation_launch_20261106_eval_v2'
RUN=ROOT/'logs/c010_saved_endpoint_evaluation_real_20261106_eval_v2'


def read(path):return json.loads(Path(path).read_text('utf-8'))
def bind(path):
    path=Path(path).resolve();raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def bound_read(row):
    assert bind(row['path'])==row
    return read(row['path'])
def save(name,value):
    with (PREP/name).open('x',encoding='utf-8') as stream:json.dump(value,stream,indent=2,allow_nan=False)


def main():
    import psutil
    supervisor=read(PREP/'supervisor_result_v1.json');owner=read(RUN/'owner_result_v1.json')
    metrics=read(RUN/'metrics_result.json');plan=read(PREP/'active_plan_v1.json')
    quality=bound_read(metrics['decision_index']);risk=read(RUN/'fixed_risk/summary.json')
    generation=read(RUN/'generation_complete.json')
    assert supervisor['status']=='SAVED_ENDPOINT_EVALUATION_COMPLETE' and supervisor['actual_owner_launches']==1
    assert owner['status']=='OWNED_ATTEMPT_CLOSED_NOT_SCIENTIFIC_ADMISSION'
    assert supervisor['error'] is owner['error'] is None and supervisor['cleanup_errors']==owner['cleanup_errors']==[]
    for receipt in (supervisor,owner):
        assert receipt['owned_exit_observation']['all_recorded_owned_identities_exited']
        for row in receipt['owned_exit_observation']['rows']:
            try:
                p=psutil.Process(row['pid'])
                assert not (p.create_time()==row['create_time'] and p.is_running())
            except psutil.NoSuchProcess:pass
    expected=dict(model_calls=24768,training_model_calls=0,generation_model_calls=24000,update_attempts=0,completed_updates=0)
    assert metrics['actual_counts']==expected and metrics['evaluation_only'] is True
    assert metrics['optimizer_constructions']==metrics['backward_or_VJP']==metrics['checkpoint_writes']==0
    assert len(generation['receipts'])==30 and Counter(r['track'] for r in generation['receipts'])==dict(E9=10,A_nine=10,B_four=10)
    assert generation['model_calls']==generation['generation_model_calls']==24000 and generation['training_model_calls']==0
    assert metrics['fixed_risk']['root_calls']==768 and metrics['fixed_risk']['rows']==11136
    for name in ('row_index','summary','completion'):bound_read(metrics['fixed_risk'][name])
    consumer=bound_read(metrics['consumer_status'])
    assert consumer['error'] is None and consumer['status']=='JSON_DECISION_CONSUMER_COMPLETED'
    assert quality['decision']==metrics['numerical_decision']=='NO_QUALIFIED_RECIPE_THIS_PANEL'
    assert quality['errors']==[] and not quality['default_promotion']
    assert not (RUN/'STOP_REQUESTED').exists() and not list(RUN.rglob('*.tar')) and not list(RUN.rglob('*.rng'))
    for row in plan['runtime_source_bindings']:assert bind(row['path'])==row
    comparisons={}
    for name,comparison in quality['comparisons'].items():
        rows=[]
        for part in comparison['all_cost_differences']['parts']:rows.extend(bound_read(part))
        assert len(rows)==comparison['all_cost_differences']['length']==2890
        regressions=[r for r in rows if r['delta']>0]
        supplied=[]
        for part in comparison['regressions']['parts']:supplied.extend(bound_read(part))
        assert supplied==regressions and len(regressions)==comparison['regressions']['length']
        families=defaultdict(Counter);groups=defaultdict(Counter);clips=defaultdict(Counter)
        for row in rows:
            category='regressions' if row['delta']>0 else 'improvements' if row['delta']<0 else 'equal'
            for target,key in ((families,row['metric'].split('/')[0]),
                               (groups,'/'.join(row['metric'].split('/')[:3])),(clips,row['clip'])):
                target[key]['total']+=1;target[key][category]+=1
        risk_info={split:{field:{key:sv['fields'][field][key] for key in
            ('baseline','candidate','relative_change_percent','all_sources_decline')}
            for field in ('loss_model_pred','original_nine_total','selected_four_total')}
            for split,sv in risk['comparisons'][name]['splits'].items()}
        comparisons[name]=dict(numerical_gate=comparison['numerical_gate'],
            benefit_checks=comparison['benefit_checks'],cost_rows=2890,regressions=len(regressions),
            improvements=sum(r['delta']<0 for r in rows),equal=sum(r['delta']==0 for r in rows),
            by_family=dict(families),by_metric_group=dict(groups),by_clip=dict(clips),
            fixed_risk=risk_info,
            own_objective_declines_on_both_fixed_supports=risk['comparisons'][name]['own_objective_declines_on_both_fixed_supports'],
            complete_cost_storage=comparison['all_cost_differences'],complete_regression_storage=comparison['regressions'])
    summary=dict(status='COMPLETE_SAVED_ENDPOINT_PANEL_SUMMARY_NOT_NEW_MEASUREMENTS',
        finished_local_time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        numerical_decision=quality['decision'],comparisons=comparisons,
        actual_evaluation_counts=expected,physical_cost_difference_rows=8670,
        cost_rows_are_correlated_not_independent_samples=True,source_count=5,seed_cases=10,
        sufficient_training_proven=False,population_objective_bias_proven=False,
        naturalness_measured=False,independent_confirmation=False,default_promotion=False,
        inference='Within this exposed fixed panel and755-update budget, continuation improves the five A core aggregates; removing five gesture auxiliary terms adds no incremental support and is worse on all five B/A core aggregates. Both retain physical regressions.',
        next_scope='Read existing paired cost rows/captures to localize A residual amplitude/world-position/finger and source-specific regressions; no new training or model calls.',
        resource_receipt=owner['worker_observed_resources'],supervisor_tree_RSS_peak_bytes=supervisor['peak_sampled_owned_tree_RSS_bytes'],
        supervisor_elapsed_seconds=supervisor['elapsed_seconds'],
        input_bindings=[bind(RUN/p) for p in ('metrics_result.json','quality_decision/index.json','fixed_risk/summary.json','generation_complete.json')])
    save('panel_summary_v1.json',summary)
    closure=dict(status='SINGLE_ZERO_UPDATE_EVALUATION_COMPLETE_ATTEMPT_CONSUMED',
        actual_owner_launches=1,actual_research_worker_launches=1,actual_counts=expected,
        optimizer_constructions=0,backward_or_VJP=0,checkpoint_writes=0,
        generation_captures=30,fixed_risk_rows=11136,physical_scores=30,physical_cost_difference_rows=8670,
        decision=quality['decision'],default_promotion=False,
        all_recorded_owned_identities_exited=True,
        supervisor_recorded_identities=supervisor['owned_exit_observation']['recorded_identities'],
        owner_recorded_identities=owner['owned_exit_observation']['recorded_identities'],cleanup_errors=[],
        source_bindings_unchanged=True,saved_training_endpoints_reused_without_retraining=True,
        automatic_retry=False,automatic_resume=False,new_attempt_queued=False,
        summary_binding=bind(PREP/'panel_summary_v1.json'),
        supervisor_result_binding=bind(PREP/'supervisor_result_v1.json'),owner_result_binding=bind(RUN/'owner_result_v1.json'))
    save('activation_consumption_v1.json',closure)
    print(json.dumps(dict(status=closure['status'],decision=quality['decision'],
        comparisons={name:{'regressions':c['regressions'],'improvements':c['improvements'],
            'by_family':c['by_family'],'by_clip':c['by_clip'],
            'core_reduction_percent':[round(x['reduction']*100,4) for x in c['benefit_checks']]}
            for name,c in comparisons.items()},zero_updates=True,all_owned_exited=True),indent=2))


if __name__=='__main__':main()
