"""Independent saved-data readback using NumPy NPZ loader and original JSONs."""
from pathlib import Path
from fractions import Fraction
from decimal import Decimal
import hashlib
import json
import math
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/e471_saved_real_transfer_diagnosis_20261020'


def load(path):
    return json.loads((ROOT / path).read_bytes())


def verify(b):
    raw = (ROOT / b['path']).read_bytes()
    assert len(raw) == b['bytes'] and hashlib.sha256(raw).hexdigest() == b['sha256']


def main():
    began = time.monotonic()
    result = load(OUT.relative_to(ROOT) / 'CPU_diagnosis_result_v1.json')
    for b in result['input_bindings'] + result['artifact_bindings'] + [result['source_binding']]:
        verify(b)
    scope = load('logs/e470_real_fixed_point_20261020_v2/next_CPU_saved_real_point_diagnosis_scope_v1.json')
    actual = load(scope['original_details_binding']['path'])
    proxy = load('logs/e463_selected_physical_proxy_20261019/physical_metrics_and_all5985_primitive_diagnostics_v1.json')
    plan = load(scope['original_execution_plan_binding']['path'])
    physical = load(plan['physical_plan_binding']['path'])
    model = load(physical['inputs']['model']['binding']['path'])
    mr = load(OUT.relative_to(ROOT)/'all173_anchor_proxy_actual_margin_changes_v1.json')['rows']
    caps = {x['metric']: x['original_native_cap'] for x in model['native173_original_direct_guards']}
    for row in mr:
        k = row['metric']; cap = caps[k]
        a = actual['native']['profiles']['anchor_E346'][k]
        p = proxy['original_evaluator_diagnostics']['profiles']['fixed_candidate'][k]
        r = actual['native']['profiles']['fixed_candidate'][k]
        assert (row['anchor'],row['proxy'],row['actual'],row['original_cap']) == (a,p,r,cap)
        assert row['actual_slack'] == cap-r and row['proxy_slack'] == cap-p
        assert row['numerically_worsened'] == (r > a)
    assert len(mr)==173 and sum(r['actual']<=r['original_cap'] for r in mr)==163
    dr = load(OUT.relative_to(ROOT)/'all5985_saved_stage_decomposition_v1.json')
    failures=[];F=Fraction
    for old, p, r, row in zip(model['primitive_rows'],proxy['all5985_primitive_comparisons'],actual['all5985_actual_values'],dr['rows']):
        assert row['key']==old['key']==p['key']==r['key']
        a=F(old['base']); v=F(r['value']); q=F(p['physical_output_proxy_value']); l=F(p['original_affine_estimate'])
        assert row['affine_minus_anchor']==float(l-a)
        assert row['proxy_geometry_minus_affine']==float(q-l)
        assert row['real_transfer_minus_proxy']==float(v-q)
        for label,b,excess in [('upper',F(Decimal(old['upper_exact'])),v-F(Decimal(old['upper_exact']))),
                               ('lower',F(Decimal(old['lower_exact'])),F(Decimal(old['lower_exact']))-v)]:
            assert row[label+'_slack']==float(-excess)
            if excess>0:failures.append(2*old['index']+(label=='lower'))
    assert len(dr['rows'])==5985 and failures==[x['original_side_index'] for x in dr['all_failed_sides']]
    for row in dr['all_failed_sides']:
        assert F(row['exact_actual_slack'])==F(row['exact_proxy_slack'])-F(row['exact_consumed_margin'])<0
    output=load(OUT.relative_to(ROOT)/'saved_coordinate_displacement_v1.json')
    with np.load(ROOT/scope['actual_output_binding']['path'],allow_pickle=False) as z:r=z['fixed_candidate_committed'].copy()
    with np.load(ROOT/scope['proxy_binding']['path'],allow_pickle=False) as z:p=z['output_proxy_committed'].copy()
    with np.load(ROOT/physical['inputs']['anchor_raw']['binding']['path'],allow_pickle=False) as z:a=z['fixed_candidate_committed'].copy()
    error=r-p;step=p-a
    checks=[(np.max(np.abs(error)),output['overall']['max_absolute_difference']),
            (np.sum(error**2),output['overall']['squared_real_minus_proxy']),
            (np.linalg.norm(error)/np.linalg.norm(step),output['overall']['residual_over_proxy_step_norm'])]
    # Readback arithmetic tolerance only, never a changed scientific gate.
    assert all(math.isclose(float(x),y,rel_tol=2e-15,abs_tol=1e-16) for x,y in checks)
    for block in output['six_fixed_blocks']:
        x=error[:,block['start']:block['end'],:]
        assert math.isclose(float(np.sum(x*x)),block['squared_real_minus_proxy'],rel_tol=2e-15)
    for b in result['input_bindings']:verify(b)
    assert 'torch' not in sys.modules
    record=dict(status='PASS_INDEPENDENT_ORIGINAL_DATA_AND_NUMPY_READBACK',native_rows=173,
                primitive_rows=5985,exact_sides=11970,failed_sides=11,
                original_inputs_and_outputs_unchanged=True,new_GPU_calls=0,new_model_calls=0,
                new_parameter_points=0,new_solver_calls=0,optimizer_updates=0,
                numerical_readback_relative_tolerance=2e-15,scientific_tolerance_unchanged=0,
                seconds=time.monotonic()-began)
    with (OUT/'independent_readback_v1.json').open('x',encoding='utf8') as f:json.dump(record,f,sort_keys=True);f.write('\n')
    print(json.dumps(record))


if __name__=='__main__':main()
