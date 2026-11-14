"""Finite CPU algebra checks of one fixed path; no model or real data reads."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets.c010_endpoint_preserving_bridge_v1 import ALPHA, bridge, laplacian, recover_clean


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def distance(left, right):
    return max(abs(a - b) for a, b in zip(left, right))


def check():
    n = 34
    clean = [math.sin(i / 6) + .2 * math.cos(i / 3) for i in range(n)]
    noise = [math.sin(17 * i + .3) + .7 * math.cos(11 * i + .2) for i in range(n)]
    masks = dict(cold=[True] * n, known20=[False] * 20 + [True] * 14,
                 disjoint=[i % 7 not in (0, 1) for i in range(n)], known_all=[False] * n)
    times = (0., .02, .1, .25, .5, .9, 1.)
    rows = []
    for name, free in masks.items():
        for t in times:
            state, field = bridge(clean, noise, t, free)
            reconstructed = recover_clean(state, field, t, free)
            error = distance(clean, reconstructed)
            require(error < 2e-12, "Exact-target clean reconstruction failed")
            if t == 0:
                require(state == clean, "Clean endpoint changed")
            if t == 1:
                require(state == noise, "Gaussian source endpoint changed")
            for i in range(n):
                if not free[i]:
                    require(state[i] == (1 - t) * clean[i] + t * noise[i], "Known-row path changed")
                    require(field[i] == noise[i] - clean[i], "Known-row target changed")
            # The old clean-estimate formula is deliberately a negative control.
            old_error = distance(clean, [x - t * v for x, v in zip(state, field)])
            rows.append(dict(mask=name, time=t, reconstruction_max_error=error,
                             old_formula_max_error=old_error))
        for t in (.1, .5, .9):
            h = 1e-5
            before = bridge(clean, noise, t - h, free)[0]
            after, field = bridge(clean, noise, t + h, free)[0], bridge(clean, noise, t, free)[1]
            require(distance([(b - a) / (2 * h) for a, b in zip(before, after)], field) < 1e-9,
                    "Analytic vector target differs from path derivative")
        # Changing known-frame values must not enter free-frame correction.
        changed = [value if free[i] else value + 1000 for i, value in enumerate(noise)]
        first, second = laplacian(noise, free), laplacian(changed, free)
        require(first == second, "L mixes known values into free correction")
        require(max(abs(v) for v in laplacian([1.] * n, free)) == 0, "DC component changed")
    require(any(row['old_formula_max_error'] > .01 for row in rows), "Old-formula negative control failed")
    # A non-exact model field tests the complete linear error-transfer identity.
    free = masks['known20']; t = .5
    state, true_field = bridge(clean, noise, t, free)
    delta = [math.cos(i * 3) / 10 for i in range(n)]
    actual = recover_clean(state, [v + d for v, d in zip(true_field, delta)], t, free)
    zero_state_transfer = recover_clean([0.] * n, delta, t, free)
    require(distance([a - x for a, x in zip(actual, clean)], zero_state_transfer) < 2e-12,
            "Prediction-error transfer identity failed")
    for values, free_bad, bad_time in [([1.], [True], -1.), ([1.], [True], 2.), ([math.nan], [True], .5)]:
        try:
            bridge(values, values, bad_time, free_bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid path input accepted")
    bindings = []
    for relative in ('assets/c010_endpoint_preserving_bridge_v1.py',
                     'assets/check_c010_endpoint_preserving_bridge_v1.py',
                     'models/flow_matching.py', 'models/transformer.py'):
        data = (ROOT / relative).read_bytes()
        bindings.append(dict(path=relative, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
    return dict(status='PASS_SYNTHETIC_BRIDGE_ALGEBRA_ONLY', alpha=ALPHA,
                mask_cases=4, exact_reconstruction_cases=len(rows), analytic_derivative_cases=12,
                reconstruction_max_error=max(r['reconstruction_max_error'] for r in rows),
                old_formula_negative_control_detected=True, known_free_isolation=True,
                field_error_transfer_checked=True, DC_preserved=True,
                conditional_source_endpoint='Identical to the supplied original noise for every condition; no reordering or filtering at t=1.',
                spectral_bound='L spectrum in [0,1]; A=I-alpha*(1-t)*L and M=I-alpha*(1-t)^2*L have eigenvalues in [1/2,1].',
                risk='For eigenvalue lambda, clean-estimate field-error gain is t*(1-alpha*(1-t)*lambda)/(1-alpha*(1-t)^2*lambda)<=t; high-frequency auxiliary gradients may be weakened, not strengthened.',
                quality='NOT_EVALUATED', real_motion_or_audio_reads=0, model_calls=0,
                optimizer_updates=0, new_motion_samples=0, production_integration=False,
                old_checkpoint_compatibility=False, evidence_bindings=bindings, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    target = args.out.resolve()
    if target.suffix != '.json' or not target.is_relative_to((ROOT / 'logs').resolve()):
        raise ValueError('Fresh logs JSON required')
    result = check()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({k: result[k] for k in ('status', 'exact_reconstruction_cases', 'reconstruction_max_error', 'quality', 'production_integration')}))


if __name__ == '__main__':
    main()
