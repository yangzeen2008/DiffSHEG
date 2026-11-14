"""Verify CPU-only cached-baseline preparation, with no run authority."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e307_cached_baseline_point_v1 as p
def main():
    p.common.framework_free();protocol=p.load('protocol_v1.json');p.check(protocol)
    p.require(not (p.OUT/'run_consumed_v1.json').exists() and not (p.OUT/'user_authorization_v1.json').exists(),'No next GPU authorization or execution')
    for row in protocol['sources']+protocol['materials']+protocol['protected']:p.verify({k:row[k] for k in ('binding','identity')})
    old=ast.parse((ROOT/'assets/probe_e306_restored_finite_v1.py').read_bytes());new=ast.parse((ROOT/p.SOURCE).read_bytes())
    old_worker=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='worker')
    new_worker=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name=='worker')
    old_loop=next(n for n in ast.walk(old_worker) if isinstance(n,ast.For) and isinstance(n.iter,ast.Subscript) and ast.dump(n.iter.value)=="Name(id='protocol', ctx=Load())" and isinstance(n.iter.slice,ast.Constant) and n.iter.slice.value=='point_order')
    new_loop=next(n for n in ast.walk(new_worker) if isinstance(n,ast.For) and isinstance(n.iter,ast.Subscript) and ast.dump(n.iter.value)=="Name(id='protocol', ctx=Load())" and isinstance(n.iter.slice,ast.Constant) and n.iter.slice.value=='point_order')
    p.require(ast.dump(old_loop)==ast.dump(new_loop),'Actual scientific point evaluation AST unchanged; only point order reduced')
    cpu_path='assets/audit_e307_restored_finite_v1.py';compile((ROOT/cpu_path).read_bytes(),cpu_path,'exec')
    proposal=json.loads((ROOT/'logs/e305_restoration_proposal_20261015/proposal_review_v1.json').read_bytes())
    plan=dict(status='PREPARED_ONLY_REQUIRES_NEW_DIRECT_USER_AUTHORIZATION',protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        prepared_review_binding=p.snapshot(p.NS+'/prepared_CPU_review_v1.json')['binding'],CPU_quality_source_binding=p.snapshot(cpu_path)['binding'],
        corrected_displacement_binding=proposal['proposal_binding'],baseline_evidence_binding=p.snapshot('logs/e306_restored_finite_20261015/progress_1.json')['binding'],
        points=protocol['point_order'],actual_point_AST_unchanged=True,baseline_reused_from_archive=True,new_baseline_inference=False,
        new_calls_per_field=800,new_VJPs=0,optimizer_updates=0,re_solves=0,total_budget_seconds=300,worker_budget_seconds=250,
        activity_regions=42,quality_metrics_per_comparison=173,scientific_gate_tolerance=0,
        cpu_launch_condition='Complete successful GPU outcome; fresh CPU process before SAME original deadline',
        GPU_parent_entry='assets/probe_e307_cached_baseline_point_v1.py --run',CPU_review_entry=cpu_path,
        throughput_guaranteed=False,automatic_retries=0,new_execution_authorized=False)
    print(json.dumps(dict(status=plan['status'],binding=p.save('execution_plan_v1.json',plan))))
if __name__=='__main__':main()
