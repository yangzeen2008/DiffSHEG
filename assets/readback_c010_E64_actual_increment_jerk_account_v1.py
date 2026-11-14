"""Independent scalar readback plus existing whole-endpoint cost context.

No motion, labels, checkpoint, model, or numerical geometry is read here.
Existing E32/E64 cost records are not costs of isolated accounting terms.
"""
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require
from utils.c010_es_control_evaluation import _core, _costs

OUT = ROOT/'logs/c010_E64_actual_increment_jerk_account_CPU_20261027'
OLD = ROOT/'logs/c010_E32_authorized_single_20261026T060759Z/quality_actual/paired_metrics_v1.json'
NEW = ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z/actual_run/metrics_v1.json'


def read(p):
    p = Path(p)
    require(p.stat().st_size < 8 << 20, 'Bounded saved JSON only')
    return json.loads(p.read_text('utf8'))


def main():
    start = time.monotonic()
    p, r, q = (read(OUT/x) for x in ['plan_v1.json', 'result_v1.json', 'quadrature_readings_v1.json'])
    paths = [OUT/'plan_v1.json', OUT/'result_v1.json', OUT/'quadrature_readings_v1.json', OLD, NEW,
             Path(__file__), ROOT/'utils/c010_es_control_evaluation.py', ROOT/'utils/c010_arm_screen_gate.py']
    bindings = [file_binding(x) for x in paths]
    for binding in r['bindings']:
        require(file_binding(binding['path']) == binding, 'Original numerical result bindings')
    checks, errors = 0, []

    def close(a, b):
        nonlocal checks
        error = abs(a-b)
        require(error <= 1e-12+1e-12*max(abs(a), abs(b)), 'Independent scalar reconstruction')
        checks += 1
        errors.append(error)

    recovered = {}
    for order in p['quadrature_orders']:
        records = [row for row in q['records'] if row['order'] == order]
        weights = sorted(set((row['node'], row['weight']) for row in records))
        require(len(weights) == order, 'Exact declared node count')
        close(math.fsum(weight for _, weight in weights), 1.)
        for component in p['components']:
            rows = [row for row in records if row['component'] == component]
            require(len(rows) == order and len(set(row['node'] for row in rows)) == order, 'One row per component/node')
            vals = []
            for i in range(6):
                for row in rows:
                    close(row['raw_scale'], r['components_raw_RMS'][component])
                    close(row['derivative_half_h'][i]*row['raw_scale'], row['contribution'][i])
                val = math.fsum(row['weight']*row['contribution'][i] for row in rows)
                close(val, q['integrals'][str(order)][component][i])
                vals.append(val)
            recovered[order, component] = vals
    for i, row in enumerate(r['rows']):
        close(row['E64']-row['E32'], row['actual_change'])
        for component in p['components']:
            close(recovered[16, component][i], row['straight_connection_contributions'][component])
        error = abs(math.fsum(recovered[16, key][i] for key in p['components'])-row['actual_change'])
        require(error <= row['numerical_agreement_tolerance'], 'Actual observed metric change closes')
        close(error, row['closure_absolute_error'])

    a, b = read(OLD)['cases'][0], read(NEW)['recipes']['E'][0]
    identity = p['identity']
    require(all({key: row[key] for key in identity} == identity for row in (a, b)), 'Same actual case')
    for key in ['target_sha256', 'conditions_sha256', 'noise_sha256', 'measurement_definition']:
        require(a['candidate'][key] == b['candidate'][key], 'Same original metric context')
    key = identity['clip'], identity['seed']
    rows = {key: dict(baseline=a['candidate'], candidate=b['candidate'],
                      protected_values_equal=a['protected_values_equal'] and b['protected_values_equal'])}
    core = _core(rows, [key[0]], {key[0]: [key[1]]})
    regressions, differences = _costs(rows, 'baseline', 'candidate')
    require(len(differences) == 289, 'All original cost fields retained')
    comparison = dict(status='EXISTING_ACTUAL_WHOLE_ENDPOINT_COST_CONTEXT_ONLY', identity=identity,
                      core=core, regressions=regressions, all_cost_differences=differences,
                      regressions_count=len(regressions), existing_metrics_only=True,
                      isolated_component_costs='NOT_EVALUATED', new_GT_or_label_payload_reads=0,
                      no_new_joint_quality_admission=True, original_quality_STOP_unchanged=True)
    bounded_json(OUT/'existing_endpoint_cost_context_v1.json', comparison)
    for binding in bindings:
        require(file_binding(binding['path']) == binding, 'Original scalar inputs unchanged')
    require(not any(n.split('.')[0] in ('numpy', 'scipy', 'torch', 'models', 'trainers') for n in sys.modules),
            'Scalar readback without geometry or model')
    result = dict(status='SCALAR_READBACK_AND_ORIGINAL_COST_CONTEXT_COMPLETE', scalar_checks=checks,
                  max_absolute_scalar_reconstruction_error=max(errors),
                  numerical_geometry_independently_recomputed=False, new_motion_or_label_payload_reads=0,
                  new_models=0, new_fields=0, new_AD=0, new_updates=0,
                  actual_endpoint_cost_regressions=len(regressions),
                  CPU_seconds=time.monotonic()-start,
                  bindings=bindings+[file_binding(OUT/'existing_endpoint_cost_context_v1.json')])
    bounded_json(OUT/'scalar_readback_v1.json', result)
    print(json.dumps(dict(status=result['status'], scalar_checks=checks, max_error=max(errors),
                         original_cost_regressions=len(regressions), core=core), ensure_ascii=True))


if __name__ == '__main__':
    main()
