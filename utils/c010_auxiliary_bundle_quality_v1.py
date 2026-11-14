"""In-memory fixed-val full-network decision; no scorer, file IO or admission.

Reuses the original five benefit formulas. Structural equality of the old
168-dimensional head protection is inapplicable, never fabricated as True.
Bindings in an envelope are declarations; the separate consumer checks files.
"""
from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils import c010_arm_screen_gate as G
from utils.c010_arm_screen_metrics import FROZEN_MATH
from utils.c010_es_control_evaluation import _core, _metric


SCHEMA = 'c010_auxiliary_bundle_full_network_quality_evidence_v1'
STRUCTURE = 'NOT_APPLICABLE_FULL_NETWORK_PHYSICAL_COMPARISON_ONLY'
PARENT_SHA256 = '7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9'
PAIRINGS = (('A_vs_E9', 'E9', 'A_nine'), ('B_vs_E9', 'E9', 'B_four'),
            ('B_vs_A', 'A_nine', 'B_four'))
FROZEN_RULES = {
    'utils/c010_arm_screen_gate.py': 'd226d9ce270b9239ec238c245959238e68b67a581f2ef0f136692ce9362d18f2',
    'utils/c010_es_control_evaluation.py': '2378ea8fb06bd62ede5692a4a353794e124b0552200496f1ffa9a43e99816a17',
    'utils/c010_arm_screen_metrics.py': '278477b6feac653cad1d4546f6f7fa3c9315e6dbc4f45d6970eb541f1ae1c074',
    'utils/c010_auxiliary_bundle_prepare_v1.py': 'f2c75adbb69e78359b72da035e6bdbb4d02828132ae12b39a110ce73d266a1a3',
}


def _definition(value, source):
    C.require(isinstance(value, dict), 'Complete measurement definition required')
    fixed = dict(schema='c010_arm_motion_metrics_v1', fps=15, unique_committed_frames=60,
                 world_root_policy='fixed_zero_unmodeled_identity', skeleton_offset_unit='centimeter',
                 world_amplitude_pair_policy='unique_unordered_without_self',
                 native_SO3_amplitude_pair_policy='ordered_including_self',
                 target_digest_binds_normalized_labels_statistics_skeleton=True,
                 world_metrics_do_not_cover_finger_landmarks_orientation_or_contact=True,
                 capture_digest_is_canonical_array_not_file=True)
    for key, expected in fixed.items():
        C.require(type(value.get(key)) is type(expected) and value[key] == expected,
                  'Original measurement convention: '+key)
    support = {component: dict(first_0_30=list(range(i % 4, 30)), later_30_60=list(range(30, 60)))
               for i, component in enumerate(G.GESTURE_COMPONENTS+G.FACE_COMPONENTS)}
    expected = {name: {'first_0:30': row['first_0_30'], 'later_30:60': row['later_30_60']}
                for name, row in support.items()}
    C.require(value['segment_derivative_endpoints'] == expected, 'Original derivative support required')
    C.require(value['source_metadata_sha256'] == C.digest(source), 'Source skeleton definition binding')
    G.digest(value['statistics_sha256'], 'normalization statistics')


def _validate(payload):
    C.require(type(payload) is dict and payload['schema'] == SCHEMA, 'New full-network evidence schema')
    origin = payload['origin']
    C.require(origin in ('synthetic_fixture', 'prospective_capture'), 'Explicit origin')
    C.require(payload['structural_protection'] == STRUCTURE, 'No old protected-head claim')
    C.require(payload['motion_cache_id'] == C.VAL_CACHE_ID and payload['precision'] == 'float32'
              and payload['parent_checkpoint_sha256'] == PARENT_SHA256, 'Fixed val/E9/FP32 lineage')
    C.require(payload['rule_bindings'] == FROZEN_RULES, 'Unchanged original quality rules')
    C.check_generation_barrier(payload['generation_receipts'])
    receipts = {(r['case_id'], r['track']): r for r in payload['generation_receipts']}
    sources = payload['sources']
    C.require(type(sources) is dict and set(sources) == {c['source_key'] for c in C.cases()},
              'Exactly five bound source definitions')
    records = payload['records']
    C.require(type(records) is list and len(records) == 30, 'All ten cases and three tracks')
    cases = {c['id']: c for c in C.cases()}
    indexed = {}
    for row in records:
        case, track, packet = row['case'], row['track'], row['packet']
        C.require(case['id'] in cases and C.digest(case) == C.digest(cases[case['id']]),
                  'Exact typed fixed case identity')
        key = case['id'], track
        C.require(key in receipts and key not in indexed, 'Unknown/duplicate track or case')
        C.require(packet['origin'] == origin and packet['status'] == (
            'SYNTHETIC_METRICS_ONLY' if origin == 'synthetic_fixture'
            else 'OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS'), 'Matching metric-only origin')
        for name in ('model_calls', 'optimizer_updates'):
            G.integer(packet[name], 0, 'metric producer '+name)
        C.require(packet['runtime_and_protection_receipts_created'] is False
                  and packet['quality_admission'] == 'NOT_EVALUATED', 'Metrics do not prove runtime admission')
        C.require(packet['frozen_math_bindings'] == FROZEN_MATH, 'Original physical measurement math')
        for field in ('input_bundle_sha256', 'metadata_sha256'):
            G.digest(packet[field], field)
        metric = packet['metrics']
        _metric(metric, case['id']+'/'+track)
        _definition(metric['measurement_definition'], sources[case['source_key']])
        for name in ('conditions_sha256', 'noise_sha256'):
            C.require(metric[name] == receipts[key][name], 'Generation/measurement mismatch: '+name)
        indexed[key] = metric
    C.require(set(indexed) == set(receipts), 'No omitted case or track')
    statistics = {m['measurement_definition']['statistics_sha256'] for m in indexed.values()}
    C.require(len(statistics) == 1, 'One shared fixed normalization for all tracks/sources')
    for case in C.cases():
        group = [indexed[case['id'], track] for track in C.TRACKS]
        for name in ('target_sha256', 'conditions_sha256', 'noise_sha256', 'measurement_definition'):
            C.require(all(m[name] == group[0][name] for m in group), 'Paired '+name+' mismatch')
        for name in G.self_fields():
            C.require(all(m['self_motion'][name]['target_energy'] == group[0]['self_motion'][name]['target_energy']
                          for m in group), 'Paired target energy mismatch')
    clips = ['val_chain_%05d' % start for start in C.STARTS]
    seeds = {clip: list(C.SEEDS) for clip in clips}
    for clip in clips:
        group = [indexed[case['id'], 'E9'] for case in C.cases() if case['source_key'] == clip]
        for name in ('target_sha256', 'conditions_sha256', 'measurement_definition'):
            C.require(group[0][name] == group[1][name], 'Source target/condition mismatch across seeds')
        for name in G.self_fields():
            C.require(group[0]['self_motion'][name]['target_energy'] == group[1]['self_motion'][name]['target_energy'],
                      'Source GT energy mismatch across seeds')
    return indexed, clips, seeds


def _physical_costs(rows, from_name, to_name):
    """Original strict physical loop; no old protected_values_equal substitution."""
    regressions, differences = [], []
    for (clip, seed), row in rows.items():
        for profile in ('native173', 'segment_errors', 'world_hand_errors'):
            for name, a in row[from_name][profile].items():
                b = row[to_name][profile][name]
                item = dict(clip=clip, seed=seed, metric=profile+'/'+name, baseline=a, candidate=b, delta=b-a)
                differences.append(item)
                if b > a:
                    regressions.append(item)
    return regressions, differences


def evaluate(payload):
    """Numerical decision on supplied JSON; never starts a producer or training."""
    origin = payload.get('origin') if isinstance(payload, dict) else None
    result = dict(schema='c010_auxiliary_bundle_full_network_quality_decision_v1',
                  evidence_origin=origin, structural_protection=STRUCTURE, producer_authenticated=False,
                  runtime_admission='NOT_EVALUATED', independent_confirmation=False,
                  naturalness='NOT_MEASURED', coordination='NOT_ESTABLISHED',
                  default_promotion=False, automatic_training_extension=False,
                  evaluator_model_calls=0, evaluator_optimizer_updates=0,
                  motion_measurements_recomputed=False, population_objective_bias_proven=False)
    try:
        indexed, clips, seeds = _validate(payload)
        comparisons = {}
        for label, baseline, candidate in PAIRINGS:
            rows = {(case['source_key'], case['seed']): dict(baseline=indexed[case['id'], baseline],
                                                          candidate=indexed[case['id'], candidate])
                    for case in C.cases()}
            regressions, differences = _physical_costs(rows, 'baseline', 'candidate')
            checks = _core(rows, clips, seeds)
            C.require(len(checks) == 5 and len(differences) == 2890, 'Complete five gains and 10x289 costs')
            # Even a failed cost gate retains all benefits and all cost rows.
            gate = ('REGRESSION_STOP' if regressions else 'DEVELOPMENT_SCREEN_PASS_ONLY'
                    if all(c['passed'] for c in checks) else 'NO_MEANINGFUL_JOINT_GAIN_STOP')
            comparisons[label] = dict(baseline_track=baseline, candidate_track=candidate,
                numerical_gate=gate, benefit_checks=checks, regressions=regressions,
                all_cost_differences=differences, physical_cost_coordinates_per_case=289)
        b_passes = comparisons['B_vs_E9']['numerical_gate'] == 'DEVELOPMENT_SCREEN_PASS_ONLY'
        b_a = comparisons['B_vs_A']
        incremental = (b_passes and not b_a['regressions']
                       and all(c['no_worse'] for c in b_a['benefit_checks'])
                       and any(c['improves_five_percent'] for c in b_a['benefit_checks']))
        result.update(comparisons=comparisons, source_count=5, seed_cases=10, scoring_records=30,
            aggregation=dict(weighting='Equal seeds within source, then equal five source keys',
                             RMS='Pool energies, then square root', amplitude_error='Arithmetic means'),
            B_incremental_support_this_panel_only=incremental,
            A_qualified_this_panel_only=comparisons['A_vs_E9']['numerical_gate']=='DEVELOPMENT_SCREEN_PASS_ONLY',
            B_qualified_this_panel_only=b_passes, errors=[])
        result['decision'] = ('QUALIFIED_NUMERICAL_DEVELOPMENT_SCREEN_ONLY'
                              if result['A_qualified_this_panel_only'] or b_passes
                              else 'NO_QUALIFIED_RECIPE_THIS_PANEL')
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, AttributeError) as exc:
        result.update(decision='INCOMPLETE_EVIDENCE_STOP', errors=[str(exc)])
    result['status'] = 'SYNTHETIC_DECISION_ONLY' if origin == 'synthetic_fixture' else result['decision']
    return result
