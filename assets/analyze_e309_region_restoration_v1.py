# -*- coding: utf-8 -*-
"""Bounded CPU analysis of frozen, previously reviewed physical outputs."""
from pathlib import Path
from collections import Counter
import json, math, sys, time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as common
OUT=ROOT/'logs/e309_region_restoration_20261015'
SOURCE='assets/analyze_e309_region_restoration_v1.py'
INPUTS={
    'before':'logs/e302_six_full_finite_20261014/author_review_v1.json',
    'after':'logs/e308_saved_restoration_output_20261015/author_review_v1.json',
    'bounds':'logs/e303_activity_restoration_20261014/native_interval_bank_v1.json',
    'proposal':'logs/e305_restoration_proposal_20261015/proposal_review_v1.json',
    'decomposition':'logs/e308_saved_restoration_output_20261015/merit_endpoint_decomposition_v1.json',
    'before_receipt':'logs/e302_nested_physical_20261014_r2/delivery_receipt_v1.json',
    'after_receipt':'logs/e308_saved_restoration_output_20261015/delivery_receipt_v1.json'}
def read(path):return json.loads((ROOT/path).read_bytes())
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(value,f,sort_keys=True,allow_nan=False)
    return common.snapshot(OUT/name)['binding']
def prepare():
    common.framework_free();common.require(not OUT.exists(),'New CPU analysis only')
    rows={k:common.snapshot(v) for k,v in INPUTS.items()}
    common.require(sum(x['binding']['bytes'] for x in rows.values())<2<<20,'Small frozen numerical ledgers only')
    OUT.mkdir();print(json.dumps(dict(status='PREPARED_CPU_REGION_ANALYSIS',binding=save('protocol_v1.json',dict(source=common.snapshot(SOURCE),inputs=rows,CPU_seconds=120,new_GPU_calls=0,new_VJPs=0,new_solutions=0,new_updates=0,scientific_gate_tolerance=0,automatic_retries=0)))))
def main():
    common.framework_free();protocol=read(OUT/'protocol_v1.json');common.verify(protocol['source'])
    common.require(not (OUT/'run_consumed_v1.json').exists(),'One CPU analysis')
    start=time.monotonic()
    def budget():common.require(time.monotonic()-start<protocol['CPU_seconds'],'CPU analysis bound')
    save('run_consumed_v1.json',dict(source_binding=protocol['source']['binding'],new_GPU_calls=0))
    for row in protocol['inputs'].values():common.verify(row,budget)
    data={k:read(row['binding']['path']) for k,row in protocol['inputs'].items()}
    before,after=data['before'],data['after'];intervals=data['bounds']['intervals'];proposal=data['proposal']
    common.require(after['status']=='SAVED_OUTPUT_LOCAL_REGRESSION_STOP' and not after['end_to_end_execution_admitted'],'Existing candidate STOP unchanged')
    for role,receipt_role in [('before','before_receipt'),('after','after_receipt')]:
        b=protocol['inputs'][role]['binding'];common.require(b in data[receipt_role]['bindings'],'Numerical review bound in its delivery receipt')
    point_before='six_full_group_proposed_point';point_after='restored_proposed_point'
    old={x['key']:x for x in before['independent_amplitude_rows'] if x['point']==point_before}
    new={x['key']:x for x in after['independent_amplitude_rows'] if x['point']==point_after}
    gates_old={x['key']:x for x in before['all_original_full_and_block_activity_intervals']}
    gates_new={x['key']:x for x in after['all_original_full_and_block_activity_intervals']}
    common.require(len(intervals)==42 and set(old)==set(new)==set(gates_old)==set(gates_new)==set(intervals),'Every original region')
    rows=[];transition=Counter();errors=[]
    for key,b in intervals.items():
        budget();A0,A1=old[key]['native'],new[key]['native'];B=b['target_amplitude'];base_error=b['baseline_amplitude_error']
        statuses=[]
        for A,gate in [(A0,gates_old[key]),(A1,gates_new[key])]:
            error=abs(A-B);errors.append(abs(error-gate['candidate_error']))
            status='PASS' if error<=base_error else 'BELOW_LOWER' if A<B else 'ABOVE_UPPER'
            common.require(status==gate['status'],'Exact original amplitude-error gate reconstructed')
            statuses.append(status)
        P0,P1=A0*A0,A1*A1;L,U=b['lower_energy'],b['upper_energy']
        x=[max(0.,P0-U),max(0.,L-P0)];y=[max(0.,P1-U),max(0.,L-P1)]
        S=math.fsum(2*u*(v-u) for u,v in zip(x,y));Q=math.fsum((v-u)**2 for u,v in zip(x,y))
        M0=math.fsum(u*u for u in x);M1=math.fsum(v*v for v in y)
        common.require(math.isclose(M1-M0,S+Q,abs_tol=1e-17),'Region squared-residual endpoint identity')
        old_fail,new_fail=statuses[0]!='PASS',statuses[1]!='PASS'
        label='persistent' if old_fail and new_fail else 'resolved' if old_fail else 'introduced' if new_fail else 'retained_pass'
        transition[label]+=1
        rows.append(dict(key=key,group=key.split('/')[0],support=key.split('/')[1],before_status=statuses[0],after_status=statuses[1],transition=label,
            side_flip=bool(old_fail and new_fail and statuses[0]!=statuses[1]),before_amplitude=A0,after_amplitude=A1,target_amplitude=B,
            before_amplitude_error=abs(A0-B),after_amplitude_error=abs(A1-B),baseline_amplitude_error=base_error,
            lower_energy=L,upper_energy=U,before_energy=P0,after_energy=P1,before_merit=M0,after_merit=M1,
            merit_change=M1-M0,residual_cross_term=S,residual_squared_change=Q,
            inactive_at_anchor=not any(x),zero_squared_merit_output_gradient_at_anchor=not any(x),
            scalar_energy_merit_derivative_at_anchor=2*x[0]-2*x[1]))
    grouped=[]
    for g in proposal['groups']:
        group_rows=[x for x in rows if x['group']==g];M0=math.fsum(x['before_merit'] for x in group_rows);M1=math.fsum(x['after_merit'] for x in group_rows)
        S=math.fsum(x['residual_cross_term'] for x in group_rows);Q=math.fsum(x['residual_squared_change'] for x in group_rows)
        common.require(math.isclose(M0,proposal['actual_merits'][g],abs_tol=1e-17,rel_tol=1e-10) and math.isclose(M1,after['restoration_merits'][g]['corrected'],abs_tol=1e-17,rel_tol=1e-10),'Native endpoints match reviewed merits')
        entry=dict(group=g,before_failures=sum(x['before_status']!='PASS' for x in group_rows),after_failures=sum(x['after_status']!='PASS' for x in group_rows),before_merit=M0,after_merit=M1,ratio=M1/M0,
            cross_term=S,squared_change=Q,merit_change=M1-M0,saved_parameter_linear_product=proposal['saved_correction_merit_products'][g],
            mapping_remainder=S-proposal['saved_correction_merit_products'][g],full_parameter_remainder=M1-M0-proposal['saved_correction_merit_products'][g])
        grouped.append(entry)
    metrics=[]
    for new_label,old_label in [('restored_vs_unmoved_B1','projection_vs_unmoved_B1'),('restored_vs_archived_CFM','projection_vs_archived_CFM'),('restored_vs_archived_joint','projection_vs_archived_joint')]:
        c=after['original_complete_quality_comparisons'][new_label]
        # Obtain the matching original label without assuming a historical spelling.
        choices=[v for k,v in before['original_complete_quality_comparisons'].items() if k.split('_vs_',1)[-1]==new_label.split('_vs_',1)[-1]]
        common.require(len(choices)==1,'Same original reference for all metrics');old_c=choices[0]
        old_rows={x['metric']:x for x in old_c['rows']};new_rows={x['metric']:x for x in c['rows']}
        common.require(len(new_rows)==173 and set(old_rows)==set(new_rows),'Same complete original metric set')
        families=Counter();changes=Counter();details=[]
        for key,x in new_rows.items():
            common.require(x['baseline']==old_rows[key]['baseline'],'Exactly same metric reference')
            fail=x['difference']>0;old_fail=old_rows[key]['difference']>0
            family=key.split('/')[1] if key.startswith('component_mse/') else key.split('/')[0]
            if fail:families[family]+=1
            state='persistent' if old_fail and fail else 'resolved' if old_fail else 'introduced' if fail else 'retained_nonregression'
            changes[state]+=1
            if fail:details.append(dict(metric=key,family=family,before_difference=old_rows[key]['difference'],after_difference=x['difference'],transition=state))
        common.require(sum(families.values())==c['regression_count'],'All reported regressions accounted for')
        metrics.append(dict(reference=new_label,before_regressions=old_c['regression_count'],after_regressions=c['regression_count'],families=dict(families),transitions=dict(changes),remaining_regressions=details))
    common.require(transition['persistent']+transition['resolved']==23 and transition['persistent']+transition['introduced']==13,'Old and new region counts retained')
    budget();result=dict(status='PASS_FROZEN_REGION_AND_METRIC_ATTRIBUTION_ONLY',protocol_binding=common.snapshot(OUT/'protocol_v1.json')['binding'],
        region_rows=rows,region_transitions=dict(transition),group_rows=grouped,metric_attributions=metrics,
        independent_exact_gate_checks=84,gate_error_max_difference=max(errors),endpoint_region_identities=42,
        side_flips=[x['key'] for x in rows if x['side_flip']],
        aggregate_parameter_maps_available=6,individual_region_parameter_maps_available=0,missing_region_maps_not_reconstructed=True,
        new_GPU_calls=0,new_VJPs=0,new_solutions=0,new_updates=0,candidate_STOP_retained=True,quality='NOT_EVALUATED',training_admitted=False,CPU_seconds=time.monotonic()-start)
    print(json.dumps(dict(status=result['status'],transitions=dict(transition),metrics=[dict(reference=x['reference'],families=x['families'],transitions=x['transitions']) for x in metrics],binding=save('analysis_v1.json',result))))
if __name__=='__main__':
    if sys.argv[1:]==['--prepare']:prepare()
    elif sys.argv[1:]==['--run']:main()
    else:print('DESCRIBE_CPU_ONLY_NO_NEW_CANDIDATE')
