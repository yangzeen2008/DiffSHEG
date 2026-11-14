"""Default-closed paired learning and evaluation handoff. Metadata/CPU only.

Real ports require future independently admitted owner transport. No tokens,
model imports, payload reads, process launch or quality measurement at import.
"""
import copy
import hashlib
import json

from assets.c010_antithetic_learning_backend_v1 import LearningStop, require


ARMS = ('I', 'AT')
SLOTS = {'A_nine': 'I', 'B_four': 'AT'}
ANCHOR_FIELDS = ('model', 'Adam_state', 'Adam_step', 'layout', 'initial_RNG',
                 'orders', 'first_endpoint_schedule', 'time_schedule', 'other_schedule')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def disabled_contract():
    return dict(schema='c010_antithetic_pair_flow_v1', execution_enabled=False,
        training_authorized=False, evaluation_authorized=False, automatic_retry=False, queue=[],
        stage_order=['TRAIN_I', 'TRAIN_AT', 'EVALUATE'], independent_fresh_workers=True,
        parent_checkpoint_only=True, forbid_endpoint_chaining=True,
        expected_train_per_arm=dict(root_calls=3010, VJPs=3010, updates=755, Adam_step=2265),
        expected_evaluation=dict(generation_root_calls=24000, risk_root_calls=768,
                                 generation_receipts=30, scoring_inputs=30, updates=0, VJPs=0),
        total_root_calls=30788, total_training_updates=1510,
        track_slots=copy.deepcopy(SLOTS), all_30_before_any_labels=True,
        default_promotion=False, quality_rules_changed=False)


def _identity(value):
    require(type(value) is dict and set(value) == {'pid', 'create_time'}
            and type(value['pid']) is int and value['pid'] > 0
            and type(value['create_time']) in (int, float) and value['create_time'] > 0,
            'Exact process creation identity required')
    return value['pid'], value['create_time']


class GenerationBarrier:
    def __init__(self, family, endpoints, cases):
        self.family, self.endpoints, self.cases = family, endpoints, tuple(cases)
        require(len(self.cases) == 10 and len(set(self.cases)) == 10, 'Fixed ten cases')
        self.rows, self.labels_open = {}, False

    def add(self, row):
        require(not self.labels_open, 'Generation barrier already consumed')
        require(row['family'] == self.family and row['track'] in ('E9', 'I', 'AT')
                and row['case_id'] in self.cases and row['status'] == 'GENERATION_COMPLETE'
                and row['frames'] == 60 and row['label_payload_reads'] == 0,
                'Exact current condition-only generation receipt')
        require(row['endpoint_sha256'] == self.endpoints[row['track']]['sha256'], 'Wrong generation endpoint')
        key = row['case_id'], row['track']
        require(key not in self.rows, 'Duplicate case/track')
        self.rows[key] = copy.deepcopy(row)

    def open_labels(self):
        expected = {(case, track) for case in self.cases for track in ('E9', 'I', 'AT')}
        require(set(self.rows) == expected, 'All30 generation barrier before any labels')
        for case in self.cases:
            rows = [self.rows[case, track] for track in ('E9', 'I', 'AT')]
            require(len({r['conditions_sha256'] for r in rows}) == 1
                    and len({r['noise_sha256'] for r in rows}) == 1,
                    'Matched evaluation conditions and noise across current tracks')
        self.labels_open = True
        return dict(family=self.family, generation_complete=True, receipts=30,
                    receipt_digest=digest(sorted(self.rows.values(), key=lambda r: (r['case_id'], r['track']))))


class ExistingEvaluationBridge:
    """Private legacy slots point only to the two NEW immutable endpoints."""
    def run(self, *args, **kwargs):
        raise LearningStop('PAIR_EVALUATION_DISABLED_NO_NEW_OWNER')

    def exercise_cpu_fixture(self, port, *args, **kwargs):
        require(getattr(port, 'synthetic_only', False) is True, 'CPU evaluation fixture only')
        return self._body(port, *args, **kwargs)

    def _body(self, port, family, endpoints, cases):
        barrier = GenerationBarrier(family, endpoints, cases)
        mapping = {'E9': 'E9', **SLOTS}
        slots = {slot: dict(copy.deepcopy(endpoints[track]), arm=slot, source_arm=track)
                 for slot, track in mapping.items()}
        # Existing model producers use A_nine/B_four as slots, never old artifacts.
        rows = port.generate_current_slots(slots, family)
        reverse = {slot: track for slot, track in mapping.items()}
        for row in rows:
            require(row['track'] in reverse, 'Unknown evaluator track slot')
            converted = copy.deepcopy(row)
            converted['track'] = reverse[row['track']]
            barrier.add(converted)
        unlock = barrier.open_labels()
        result = port.measure_original_risk_and_quality(slots, rows, unlock)
        expected = dict(generation_root_calls=24000, risk_root_calls=768,
                        generation_receipts=30, scoring_inputs=30, updates=0, VJPs=0)
        require(result['counts'] == expected and result['family'] == family,
                'Full original evaluation counts and current family required')
        require(result['numerical_complete'] is True and result['default_promotion'] is False
                and result['quality_rules_changed'] is False, 'Complete unchanged numerical decision')
        return dict(result, semantic_slots=mapping, independent_confirmation=False,
                    generation_barrier=unlock, current_endpoints_digest=digest(endpoints))


class PairCoordinator:
    def __init__(self):
        self.used = False

    def run(self, *args, **kwargs):
        raise LearningStop('PAIR_FLOW_DISABLED_NO_EXPLICIT_START_OR_OWNER')

    def exercise_cpu_fixture(self, ports, contract):
        require(getattr(ports, 'synthetic_only', False) is True, 'Only new CPU integration fixtures')
        require(contract == disabled_contract(), 'Exact disabled declaration')
        return self._body(ports, contract)

    def _body(self, ports, contract):
        require(not self.used, 'Single attempt; no retry')
        self.used = True
        family, anchor, workers = ports.family, None, set()
        endpoints = {'E9': copy.deepcopy(ports.parent_binding)}
        stages, error = [], None
        try:
            for arm in ARMS:
                packet = ports.train_fresh_parent(arm, copy.deepcopy(ports.parent_binding), family)
                stages.append(copy.deepcopy(packet))  # Keep even a rejected/partial packet.
                require(packet['status'] == 'PASS_TRAINING_ARM_ONLY_NOT_QUALITY'
                    and packet['arm'] == arm and packet['family'] == family, 'Current complete training arm required')
                identity = _identity(packet['worker'])
                require(identity not in workers, 'Each arm needs a distinct cold process identity')
                require(packet['all_owned_identities_exited'] is True, 'Prior arm must exit before next restore')
                workers.add(identity)
                require(packet['restore_parent_sha256'] == ports.parent_binding['sha256']
                    and packet['loaded_from'] == 'ORIGINAL_PARENT_ONLY', 'No warm endpoint chaining')
                require(packet['counts'] == contract['expected_train_per_arm'], 'Exact complete arm counts')
                require(set(packet['restore_anchor']) == set(ANCHOR_FIELDS), 'Complete matched initial state anchor')
                if anchor is None:
                    anchor = copy.deepcopy(packet['restore_anchor'])
                else:
                    require(packet['restore_anchor'] == anchor, 'Independent parent/moments/RNG/orders must match')
                require(packet['restore_anchor']['Adam_step'] == 1510, 'Original Adam1510')
                endpoint = packet['endpoint']
                require(endpoint['source_arm'] == arm and endpoint['family'] == family
                    and endpoint['epoch'] == 14 and endpoint['additional_updates'] == 755,
                    'Only fixed newly produced e014 endpoint')
                require(endpoint['sha256'] != ports.parent_binding['sha256'], 'Parent cannot stand in for new endpoint')
                endpoints[arm] = copy.deepcopy(endpoint)
            packet = ports.evaluate_fresh_process(copy.deepcopy(endpoints), family)
            stages.append(copy.deepcopy(packet))
            require(packet['status'] == 'COMPLETE_NUMERICAL_EVALUATION_NOT_QUALITY_PASS'
                and packet['family'] == family and packet['all_owned_identities_exited'] is True,
                'Complete current evaluation and process closure')
            require(_identity(packet['worker']) not in workers, 'Evaluation uses a separate no-optimizer worker')
            expected = contract['expected_evaluation']
            require(packet['evaluation']['counts'] == expected, 'No hidden learning in evaluation')
            require(packet['evaluation']['semantic_slots'] == {'E9': 'E9', **SLOTS}, 'Explicit evaluator slots')
            require(packet['evaluation']['current_endpoints_digest'] == digest(endpoints)
                and packet['evaluation']['generation_barrier']['family'] == family
                and packet['evaluation']['generation_barrier']['generation_complete'] is True,
                'Evaluation must bind these newly produced endpoints and all30 barrier')
            require(packet['evaluation']['default_promotion'] is False, 'No default promotion')
        except BaseException as exc:
            error = dict(type=type(exc).__name__, message=str(exc))
        return dict(status='STOP' if error else 'PASS_CPU_PAIR_HANDOFF_ONLY' if ports.synthetic_only
                    else 'COMPLETE_PAIRED_NUMERICAL_RUN_NOT_QUALITY_PASS', family=family,
                    stages=stages, error=error, endpoints=endpoints,
                    actual_research_updates=0 if ports.synthetic_only else None,
                    confirmed_completed_training_updates=0 if ports.synthetic_only else
                        sum(s.get('counts', {}).get('updates', 0) for s in stages[:2]),
                    numerical_quality_success_not_assumed=True, automatic_retry=False, queue=[])
