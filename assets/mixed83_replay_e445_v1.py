# coding: utf-8
"""Checked83-row adapter for unchanged generic numerical/exact E438 kernels."""
from assets.correction_problem_e438_v1 import Problem, exact_review


def accounting(model, rows, require):
    indices = {r['primitive_index'] for r in rows}
    require(len(rows) == len(indices) == 83, 'Exactly83 distinct factor rows')
    require(all(model['primitive_rows'][i]['family'] != 'raw_face' for i in indices),
            'Squared factors never replace raw-face affine rows')
    unknown = sum(r['family'] != 'raw_face' and r['index'] not in indices
                  for r in model['primitive_rows'])
    raw = sum(r['family'] == 'raw_face' for r in model['primitive_rows'])
    require(unknown == 2842 and raw == 3060 and len(model['primitive_rows']) == 5985,
            'Full83/2842/3060 accounting')
    return dict(modeled_squared_rows=len(indices), unknown_squared_curvature_rows=unknown,
                raw_face_affine_rows=raw)


def problem83(np, model, A, rows, factors, scale_reference, budget, require):
    accounting(model, rows, require)
    return Problem(np, model, A, rows, factors, scale_reference, budget, require)


def exact83(model, A, rows, factors, coefficients, budget, require):
    counts = accounting(model, rows, require)
    result = exact_review(model, A, rows, factors, coefficients, budget)
    # The shared exact arithmetic loop uses its dynamic row lookup. Its legacy
    # return metadata alone contains69/2856; startup AST validation verifies this.
    require(result['modeled_squared_rows'] == 69 and
            result['unknown_squared_curvature_rows'] == 2856,
            'Known legacy metadata boundary; no silent kernel drift')
    result.update(counts)
    result['accounting_source'] = 'validated83-row input; legacy kernel metadata corrected explicitly'
    return result
