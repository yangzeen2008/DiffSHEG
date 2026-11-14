"""CPU preparation helpers only. No files, models, optimizer, sampler or launcher.

Tensor selection preserves the caller's original weighted loss graph. Receipt
checks validate declared metadata, not the contents of a real loaded model.
Deferred readers enforce this API's scoring order, not an OS security boundary.
"""
import copy
import hashlib
import json
import re

ORIGINAL_TERMS = ('loss_model_pred', 'loss_vel_rec', 'loss_temporal_tail',
                  'loss_acc_rec', 'loss_jerk_rec', 'loss_expression_vel',
                  'loss_expression_acc', 'loss_expression_jerk', 'loss_x0_rec')
SELECTED_TERMS = ('loss_model_pred', 'loss_expression_vel',
                  'loss_expression_acc', 'loss_expression_jerk')
ARMS = ('A_nine', 'B_four')
TRACKS = ('E9', 'A_nine', 'B_four')
VAL_CACHE_ID = '95337d7cf22c4b16b4a7c3906ad40658'
TRAIN_CACHE_ID = 'aca2e0b895c84e839f2f08754ceaf7d2'
STARTS = (0, 1000, 2000, 3000, 4000)
SEEDS = (1234, 4321)
OPENED_INDICES = tuple(i for start in STARTS for i in range(start, start+20))
CONDITION_KEYS = {'indices', 'aud_feat', 'pretrain_aud_feat', 'id'}
LABEL_KEYS = {'indices', 'target', 'sem', 'aa_mean', 'aa_std', 'face_mean', 'face_std'}
MATCH_FIELDS = ('parent_checkpoint_sha256', 'parent_model_state_sha256',
    'parent_adam_state_sha256', 'trainable_names_sha256', 'trainable_layout_sha256',
    'normalization_sha256', 'epoch_order_sha256', 'draw_schedule_sha256',
    'dropout_schedule_sha256', 'initial_rng_state_sha256', 'optimizer_config_sha256',
    'batch_config_sha256', 'bridge_prefix_config_sha256', 'model_mode_config_sha256',
    'evaluation_sampler_config_sha256')

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode('utf-8')).hexdigest()

def sha(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None

def cases():
    return [dict(id='val_chain_%05d_seed_%d' % (start, seed),
                 source_key='val_chain_%05d' % start, split='val',
                 cache_id=VAL_CACHE_ID, window_indices=list(range(start, start+4)),
                 seed=seed, frames=60, commits=[30, 10, 10, 10])
            for start in STARTS for seed in SEEDS]

def case_by_id(case_id):
    result = [c for c in cases() if c['id'] == case_id]
    require(len(result) == 1, 'One fixed val case required')
    return result[0]

def disabled_contract():
    contract = dict(schema='c010_auxiliary_bundle_CPU_preparation_v1',
        execution_enabled=False, training_authorized=False, execution_ready=False,
        recipe={'A_nine': list(ORIGINAL_TERMS), 'B_four': list(SELECTED_TERMS)},
        terms_already_weighted=True, full_trainable_scope='FULL_ORIGINAL_ENCODER_PARAMETERS',
        proposal=dict(parent_adam_step=1510, updates_per_arm=755, common_LR=2e-5,
                      microbatch=128, accumulation=2, training_cache_id=TRAIN_CACHE_ID),
        cases=cases(), scoring_tracks=list(TRACKS), expected_generation_receipts=30,
        val_skeleton_source_bindings=None, numerical_owner_budget=None,
        real_model_state_authenticated=False, real_data_materialized=False,
        runtime_adapter_implemented=False, automatic_retry=False, queue=[])
    contract['contract_sha256'] = digest(contract)
    return contract

def check_disabled_contract(contract):
    expected = disabled_contract()
    require(contract == expected, 'Exact disabled CPU template; no activation or scope edits')
    return dict(status='CPU_TEMPLATE_ONLY_NOT_EXECUTION_ADMISSION', training_authorized=False)

def select_backward_scalar(terms, original_total, arm):
    """No reweighting. A returns the exact original total, preserving sum order."""
    import torch
    require(type(terms) is dict and set(terms) == set(ORIGINAL_TERMS),
            'All nine original named components are mandatory for both arms')
    require(arm in ARMS, 'Explicit A_nine or B_four required')
    values = [original_total] + [terms[name] for name in ORIGINAL_TERMS]
    require(all(torch.is_tensor(v) and v.ndim == 0 and v.dtype == torch.float32
                and v.requires_grad for v in values), 'Live FP32 scalars, not detached logs')
    require(len({v.device for v in values}) == 1, 'One graph device')
    require(bool(torch.isfinite(torch.stack([v.detach() for v in values])).all()),
            'All original components must be finite, including excluded ones')
    expected_total = terms[ORIGINAL_TERMS[0]].detach().clone()
    for name in ORIGINAL_TERMS[1:]:
        expected_total = expected_total + terms[name].detach()
    require(torch.equal(original_total.detach(), expected_total),
            'Original total must contain the weighted nine terms in original sum order')
    if arm == 'A_nine':
        return original_total
    scalar = terms[SELECTED_TERMS[0]]
    for name in SELECTED_TERMS[1:]:
        scalar = scalar + terms[name]
    return scalar

def check_pair_metadata(reference, arm_a, arm_b):
    """Compare declarations only; cannot certify a real model or Adam load."""
    for item in (reference, arm_a, arm_b):
        require(item.get('scope') == 'FULL_ORIGINAL_ENCODER_PARAMETERS',
                'Full original scope required, not frozen-parent head scope')
        require(item.get('train_cache_id') == TRAIN_CACHE_ID and
                item.get('adam_step') == 1510, 'Same parent step and train cache')
        require(item.get('origin') in ('SYNTHETIC_TEST_ONLY', 'DECLARED_RUNTIME_METADATA'),
                'Explicit metadata origin')
        require(all(sha(item.get(key)) for key in MATCH_FIELDS), 'Complete digest declarations')
    require(arm_a.get('arm') == ARMS[0] and arm_b.get('arm') == ARMS[1], 'Named paired arms')
    for key in MATCH_FIELDS + ('scope', 'train_cache_id', 'adam_step', 'origin'):
        require(reference[key] == arm_a[key] == arm_b[key], 'Paired metadata mismatch: '+key)
    return dict(status='DECLARED_METADATA_MATCH_ONLY', real_state_authenticated=False,
                actual_RNG_restore_verified=False, training_admitted=False)

def _indices(package, keys):
    import numpy as np
    require(type(package) is dict and set(package) == keys, 'Exact separated package fields')
    indices = package['indices']
    require(isinstance(indices, np.ndarray) and indices.dtype == np.int64
            and indices.shape == (100,), 'Original dev100 index schema')
    require(len(set(indices.tolist())) == 100 and set(indices.tolist()) == set(OPENED_INDICES),
            'Unique original opened val100 indices; no train or sealed rows')
    return {int(value): i for i, value in enumerate(indices)}

def select_conditions(package, case_id):
    """Array transformation only; no NPZ/LMDB opening and no GT/sem allowed."""
    import numpy as np
    index = _indices(package, CONDITION_KEYS)
    case = case_by_id(case_id)
    for name, shape, dtype in (('aud_feat', (100,34,128), np.float32),
                             ('pretrain_aud_feat', (100,34,1024), np.float32),
                             ('id', (100,1), np.int32)):
        a = package[name]
        require(isinstance(a, np.ndarray) and a.shape == shape and a.dtype == dtype
                and np.isfinite(a).all(), 'Original condition dtype/shape: '+name)
    positions = [index[i] for i in case['window_indices']]
    person = package['id'][positions]
    require((person == person[0]).all() and 0 <= int(person[0,0]) < 30,
            'One valid speaker bank identity across a source')
    selected = {name: package[name][positions].copy() for name in CONDITION_KEYS-{'indices'}}
    selected['indices'] = np.asarray(case['window_indices'], dtype=np.int64)
    for value in selected.values():
        value.setflags(write=False)
    return selected

def check_generation_barrier(receipts):
    """Require all30 declarations before this API calls any score label loader."""
    require(type(receipts) in (list, tuple) and len(receipts) == 30,
            'All ten cases and three tracks before scoring labels')
    expected = {(c['id'], t) for c in cases() for t in TRACKS}
    indexed = {}
    for r in receipts:
        require(type(r) is dict, 'Generation receipt mapping')
        key = (r.get('case_id'), r.get('track'))
        require(key in expected and key not in indexed, 'No missing, duplicate or extra track')
        require(r.get('status') == 'GENERATION_COMPLETE' and r.get('frames') == 60
                and r.get('split') == 'val' and r.get('cache_id') == VAL_CACHE_ID
                and r.get('mode') == 'cold_self_history' and r.get('label_payload_reads') == 0,
                'Complete cold/self-history val generation, no scoring label exposure')
        require(all(sha(r.get(k)) for k in ('conditions_sha256','noise_sha256','committed_sha256')),
                'Output, condition and noise declarations required')
        indexed[key] = copy.deepcopy(r)
    require(set(indexed) == expected, 'Exact fixed panel')
    for case in cases():
        group = [indexed[case['id'], t] for t in TRACKS]
        for field in ('conditions_sha256','noise_sha256'):
            require(len({r[field] for r in group}) == 1, 'Paired generation mismatch: '+field)
    for start in STARTS:
        a,b = [indexed['val_chain_%05d_seed_%d'%(start,s), 'E9'] for s in SEEDS]
        require(a['conditions_sha256'] == b['conditions_sha256'], 'Same source conditions across seeds')
        require(a['noise_sha256'] != b['noise_sha256'], 'Two different declared noise schedules')
    return dict(status='GENERATION_RECEIPT_STRUCTURE_PASS_NOT_PAYLOAD_AUTHENTICATION',
                generation_manifest_sha256=digest(sorted(indexed.values(), key=lambda r:(r['case_id'],r['track']))),
                real_output_payload_authenticated=False)

def _target(package, case_id):
    import numpy as np
    mapping = _indices(package, LABEL_KEYS)
    for name, shape in (('target',(100,34,192)), ('sem',(100,34)),
                        ('aa_mean',(141,)), ('aa_std',(141,)),
                        ('face_mean',(51,)), ('face_std',(51,))):
        a = package[name]
        require(isinstance(a,np.ndarray) and a.shape == shape and a.dtype == np.float32
                and np.isfinite(a).all(), 'Original scoring label schema: '+name)
    require((package['aa_std'] >= .01).all() and (package['face_std'] > 0).all(),
            'Already effective original statistics; no silent floors')
    case = case_by_id(case_id)
    windows = package['target'][[mapping[i] for i in case['window_indices']]]
    # Strict source continuity, not a model quality threshold or approximate repair.
    require(all(np.array_equal(windows[i,10:34], windows[i+1,:24]) for i in range(3)),
            'Exact 24-frame label overlaps required; never guess/average a broken chain')
    target = np.concatenate([windows[0,:30]]+[windows[i,20:30] for i in (1,2,3)])
    alternative = np.concatenate([windows[0]]+[windows[i,24:34] for i in (1,2)]+[windows[3,24:30]])
    require(target.shape == (60,192) and np.array_equal(target,alternative), 'Cold60 timeline equality')
    target.setflags(write=False)
    stats = {k: package[k].copy() for k in ('aa_mean','aa_std','face_mean','face_std')}
    for value in stats.values():value.setflags(write=False)
    return target, stats

class DeferredScoringLabels:
    """Default stores callbacks only. This is not a real runtime/OS admission."""
    def __init__(self, label_loader, source_provider):
        require(callable(label_loader) and callable(source_provider), 'Explicit deferred providers')
        self._loader, self._source = label_loader, source_provider
        self._labels = None
        self._manifest = None
        self.label_provider_calls = 0
        self.source_provider_calls = 0

    def assemble(self, case_id, receipts):
        case = case_by_id(case_id)
        barrier = check_generation_barrier(receipts)
        require(self._manifest in (None, barrier['generation_manifest_sha256']),
                'No changing the accepted generation manifest after label access')
        # Bind skeleton source before opening labels; a missing source stays a blocker.
        self.source_provider_calls += 1
        source = self._source(case['source_key'])
        require(type(source) is dict and source.get('cache_id') == VAL_CACHE_ID
                and source.get('source_key') == case['source_key']
                and sha(source.get('source_binding_sha256')) and type(source.get('source')) is dict,
                'Matching val FK source binding required; no borrowed train skeleton')
        require(source['source'].get('offset_unit') == 'centimeter'
                and source['source'].get('root_policy') == 'fixed_zero_unmodeled_identity',
                'Original diagnostic FK coordinate/units declaration')
        if self._labels is None:
            self.label_provider_calls += 1
            self._labels = copy.deepcopy(self._loader())
            self._manifest = barrier['generation_manifest_sha256']
        target, stats = _target(self._labels, case_id)
        return dict(identity=case, target=target, statistics=stats,
                    source=copy.deepcopy(source['source']), generation_barrier=barrier,
                    status='ARRAY_ASSEMBLY_ONLY_NOT_METRIC_OR_RUNTIME_ADMISSION',
                    real_source_skeleton_validated=False, real_data_identity_authenticated=False)
