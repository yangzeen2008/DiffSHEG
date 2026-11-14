# -*- coding: utf-8 -*-
"""Describe next original two-branch lifecycle gap from bound source; never launches."""
import ast,json,sys
from pathlib import Path
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e281_live_self_history_full_weighted_reference_v1 as p

def main():
    review=p.load('author_review_v1.json');p.require(review['equivalence_matches'],'Proceed design only after actual self live reference matches')
    cold_path='logs/e279_live_cold_full_weighted_reference_20261014_r2/author_review_v1.json'
    cold=json.loads((ROOT/cold_path).read_bytes());p.require(cold['equivalence_matches'],'Reviewed fullcold numerical reference')
    cfm_path='logs/e277_original_double_cfm_preflight_20261014/author_review_v1.json'
    cfm=json.loads((ROOT/cfm_path).read_bytes());p.require(cfm['status']=='AUTHOR_REVIEW_PASS_ORIGINAL_DOUBLE_CFM_CUDA_PREFLIGHT_WITH_METADATA_CORRECTION' and p.snapshot(cfm['actual_outcome_binding']['path'])['binding']==cfm['actual_outcome_binding'],'Actual qualified originalCFM evidence unchanged')
    cfm_protocol=json.loads((ROOT/'logs/e277_original_double_cfm_preflight_20261014/protocol_v1.json').read_bytes())
    for row in cfm_protocol['sources']:p.verify(row)
    protocol=p.load('protocol_v1.json')
    runtime='utils/rollout_combination_gpu_runtime.py';text=(ROOT/runtime).read_text(encoding='utf8');tree=ast.parse(text)
    counts=None
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FIELD_COUNTS' for t in node.targets):counts=ast.literal_eval(node.value)
    p.require(counts=={'cold_start':{'normal':800,'combined':1600,'reference':7200,'total':9600},'self_history':{'normal':1000,'combined':1800,'reference':7400,'total':10200}},'Original two-fresh-branch field budget from actual source')
    roles=['utils/rollout_combination_gpu_runtime.py','utils/rollout_gradient_combination.py','utils/rollout_stage0_runtime.py','assets/run_v5_rollout_stage0.py','assets/probe_e277_original_double_cfm_preflight_v1.py','assets/diagnostic_live_rollout64_v1.py','assets/diagnostic_original_noise64_v1.py']
    source_rows={r['binding']['path']:r for r in protocol['sources']}
    for path in roles:
        if path in source_rows:p.verify(source_rows[path])
    result=dict(status='PROPOSED_ORIGINAL_TWO_FRESH_BRANCH_FLOAT64_ZERO_UPDATE_ADMISSION_DESIGN',execution_ready=False,budget_issued=False,independent_review=False,
        source_binding=p.snapshot('assets/design_e281_next_two_branch_v1.py')['binding'],parent_self_review_binding=p.snapshot(p.NS+'/author_review_v1.json')['binding'],parent_cold_review_binding=p.snapshot(cold_path)['binding'],parent_CFM_qualified_review_binding=p.snapshot(cfm_path)['binding'],core_bindings=[p.snapshot(path)['binding'] for path in roles],
        completed='Separate original actualCFM ordinary/recompute plus fullcold and fullself-history live weighted reference. Current same-graph9VJP is not original two-fresh-branch full admission.',
        original_lifecycle=['Start at same B0/actual E9 parameters','Train-mode original4window trainer.final_loss VJP, seed+1000000, actual semantics/prefix20, record complete B1','Release original train graph before B0 buffer restore','Eval-mode original full RK4/50 fresh trajectory, full internal history gradient, self warm0 outsidegraph','Combined path one weighted scalar VJP, separate reference path freshly repeat originalCFM/B0/trajectory then8 unweighted VJPs','Same-order0.125 auxiliary reference; compare original_total/rollout_weighted/total separately for all552 and156042224 coordinates','Compare exact B1, live losses, normal/combined/reference commits and histories, restore parameters/buffers/options/modes/RNG; no optimizer/.grad mutation'],
        precision='Diagnostic Double network/trajectory only, original float32 true data/noise/time features retained at validated boundaries. Production defaults unchanged.',
        gradient_atol=1e-6,gradient_rtol=1e-4,coefficient=.125,engineering_only=True,
        original_RK4_FIELD_COUNTS_from_AST=counts,actual_original_CFM_fields_per_case=2,proposed_complete_model_call_caps={'cold_start':9602,'self_history':10202},
        memory_constraint='Do not retain six completeDouble maps. Stream comparisons and total arithmetic per parameter/chunk; exact originalgradient parity permits one retained original map plus joint/reference auxiliary. Measure cost and memory before signing full budget.',
        three_retained_CPU_double_map_bytes=3*156042224*8,
        additional_GPU_work_not_run=True,next_bounded_scope='Implement and physically measure one fresh self-history two-branch combined-only path with originalCFM+B0/B1 and one live weighted VJP, source-bound state review; then freeze full fresh reference budget. No simulator module or new objective/threshold.',
        original_float32_gate='0/2 unchanged',new_float64_live_reference_coverage='2/2 selected units, author reviews',original_full_two_branch_precision_gate='NOT_EVALUATED',optimizer_updates=0,training_authorized=False,sealed_outputs_read=False,quality='NOT_EVALUATED')
    print(json.dumps(dict(status=result['status'],binding=p.save('next_original_two_branch_admission_design_v1.json',result)),ensure_ascii=False))

if __name__=='__main__':main()
