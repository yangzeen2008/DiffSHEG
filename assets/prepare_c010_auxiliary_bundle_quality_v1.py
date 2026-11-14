"""Metadata/source-only preparation of the dormant joint-quality connection.

No owner token, runtime command, quality evaluation, numeric import or launcher.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils import c010_auxiliary_bundle_prepare_v1 as C
from utils import c010_arm_screen_gate as G

OUT = ROOT/'logs/c010_auxiliary_bundle_quality_CPU_20261102'


def binding(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read(path):
    return G.read_json(path)


def checked(value):
    C.require(binding(value['path']) == {k:value[k] for k in ('path', 'bytes', 'sha256')},
              'Preserve source/evidence: '+value['path'])
    return value


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def main():
    C.require(not OUT.exists(), 'Exclusive metadata preparation directory')
    prior_root = ROOT/'logs/c010_auxiliary_bundle_zero_acceptance_real_20261102_v4'
    prior = read(prior_root/'final_handoff_v1.json')
    C.require(prior['status'] == 'PASS_ZERO_UPDATE_RESTORATION_WIRING_ONLY_QUALITY_NOT_EVALUATED'
              and prior['training_authorized'] is False, 'Bound zero-update-only result')
    frozen = prior['immutable_bindings_verified']+prior['runtime_receipt_bindings']+prior['preparations']
    frozen += [prior['acceptance_readback'], prior['record'], binding(prior_root/'final_handoff_v1.json')]
    frozen = list({row['path']:row for row in frozen}.values())
    for row in frozen:
        checked(row)
    base_path = ROOT/'logs/c010_auxiliary_bundle_real_backend_CPU_20261102/disabled_wiring_spec_v1.json'
    base = read(base_path)
    C.require(base['training_authorized'] is False and base['execution_enabled'] is False
              and base['owner_budget'] is None and base['output'] is None, 'Original disabled training specification')
    sources = [ROOT/path for path in ('utils/c010_auxiliary_bundle_quality_v1.py',
        'assets/consume_c010_auxiliary_bundle_quality_v1.py',
        'assets/c010_auxiliary_bundle_quality_backend_v1.py',
        'assets/prepare_c010_auxiliary_bundle_quality_v1.py')]
    for path in sources:
        compile(ast.parse(path.read_text('utf-8')), str(path), 'exec')
    tree = ast.parse(sources[0].read_text('utf-8'))
    rules = ast.literal_eval(next(node.value for node in tree.body if isinstance(node, ast.Assign)
                                 and any(isinstance(t, ast.Name) and t.id=='FROZEN_RULES' for t in node.targets)))
    for relative, expected in rules.items():
        C.require(binding(ROOT/relative)['sha256'] == expected, 'Frozen quality formulas and schemas')
    counts = dict(native173=len(G.native_fields()), segment_errors=len(G.segment_fields()),
                  world_hand_errors=len(G.world_fields()), self_motion=len(G.self_fields()))
    C.require(counts == dict(native173=173, segment_errors=64, world_hand_errors=52, self_motion=72),
              'Original physical field inventory')
    spec = copy.deepcopy(base)
    spec.update(schema='c010_auxiliary_bundle_joint_quality_wiring_v1',
        quality_connector=binding(sources[2]), quality_consumer=binding(sources[1]),
        quality_evaluator=binding(sources[0]), original_backend_source=binding(ROOT/'utils/c010_auxiliary_bundle_real_backend_v1.py'),
        original_disabled_spec=binding(base_path),
        metric_policy='Original producer followed by separate bounded JSON decision; no runtime admission',
        structural_protection='NOT_APPLICABLE_FULL_NETWORK_PHYSICAL_COMPARISON_ONLY',
        quality_contract=dict(status='IMPLEMENTED_STATIC_ONLY_NOT_EVALUATED',
            decisions=['A_vs_E9', 'B_vs_E9', 'B_vs_A'], source_count=5, seed_cases=10, scoring_records=30,
            field_counts=counts, physical_coordinates_per_case=289,
            all_cost_rows_per_comparison=2890, all_cost_rows_three_comparisons=8670,
            independent_sample_count_is_not_cost_row_count=True,
            core_math='Original _core, five checks with unchanged 0.95 and zero-baseline rules',
            physical_costs='Every raw coordinate candidate <= baseline; no tolerance, no averaging away regressions',
            B_incremental='B qualifies vs E9, no B/A cost regression, all five no worse and at least one positive-baseline 5 percent gain',
            RMS_aggregation='Equal seed energies within source, then equal five sources, then square root',
            amplitude_aggregation='Equal seed errors within source, then equal five sources',
            output='Lossless detail shards <=256 rows; exact reconstruction check; no dropped regressions/benefits',
            consumer_wall_seconds=60, consumer_input_bytes=32<<20, consumer_output_bytes=32<<20,
            consumer_file_bytes=1<<20, consumer_renews_score_deadline=False,
            JSON_only_not_independent_producer_authentication=True,
            default_promotion=False, automatic_training_extension=False))
    C.require(spec['fixed_scope'] == base['fixed_scope'] and spec['owner_budget'] is None
              and spec['output'] is None and spec['execution_ready'] is False, 'No activation or training scope change')
    OUT.mkdir()
    save(OUT/'disabled_quality_wiring_spec_v1.json', spec)
    save(OUT/'source_preservation_v1.json', dict(immutable_bindings_verified=frozen,
        new_source_bindings=[binding(p) for p in sources], rule_bindings=rules,
        old_backend_and_spec_unchanged=True, v4_acceptance_not_repeated=True))
    save(OUT/'static_preparation_v1.json', dict(status='JOINT_QUALITY_SOURCE_IMPLEMENTED_STATIC_ONLY',
        compiled_sources=4, schema_enumeration_only=True, decision_evaluate_called=False,
        metric_producer_called=False, synthetic_fixtures_run=0,
        old_tests_repeated=0, model_calls=0, backward_or_VJP=0, optimizer_updates=0,
        new_scores=0, research_payload_reads=0, training_authorized=False, owner_started=False,
        decision_runtime_verified=False, queue_created=False))
    C.require(not any(k.split('.')[0] in ('torch', 'numpy', 'models', 'trainers', 'datasets') for k in sys.modules),
              'Metadata-only preparation must not import numerical or neural modules')
    print('JOINT_QUALITY_STATIC_PREPARATION_ONLY: no evaluation or runtime')


if __name__ == '__main__':
    main()
