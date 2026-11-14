"""New namespace endpoint capture and separate CPU metric adapter.

No checkpoint loader/launcher. Capture has no label argument. Scoring requires
explicit captures and matching label callback; it never starts an executor.
"""
import hashlib
import json
from pathlib import Path
import time

from utils.c010_es_control_driver import RECIPES, PROTOCOL_SHA256, require


def binding(path):
    path = Path(path)
    raw = path.read_bytes()
    return dict(path=str(path.resolve()), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def save(path, value):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def noise_digest(arrays):
    from utils.c010_arm_zero_update_pipeline import _numpy_hash
    rows = [{kind: _numpy_hash(arrays[f'noise_{kind}_{i}']) for kind in ('initial', 'prefix')}
            for i in range(4)]
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode('utf8')).hexdigest()


def capture_endpoint(executor, task, ledger, features, identity, *, output_dir, deadline, cancelled):
    import numpy as np
    import torch
    from utils.c010_arm_dual_executor import make_noise_schedule
    from utils.c010_arm_zero_update_pipeline import _tree_hash, _verify_arrays
    require(task.kind == 'development' and task.step == 8 and task.recipe in RECIPES,
            'Fixed paired endpoint task required')
    require(ledger.active is task and task.field_cap == 1600, 'Active owned ledger required')
    expected = ledger.plan['data']['development'][task.source_index]
    require(set(identity) == {'clip', 'source_speaker_id', 'window_indices', 'seed'}
            and all(identity[k] == expected[k] for k in ('clip', 'source_speaker_id', 'window_indices'))
            and identity['seed'] == task.seed and task.seed in expected['noise_seeds'],
            'Exact opened development source/noise required')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=False)
    hooks, counts = [], dict(reference=0, candidate=0)
    arrays = None
    try:
        ledger.check()
        noises = make_noise_schedule(1, task.seed, device=executor.device)
        conditions_hash = _tree_hash(features)
        noise_hash_before = _tree_hash([dict(initial=n.initial, prefix=n.prefix) for n in noises])
        head_hash = _tree_hash(dict(executor.residual.state_dict()))
        for track, model in (('reference', executor.reference), ('candidate', executor.candidate)):
            def count(module, args, track=track):
                counts[track] += 1
            hooks.append(model.register_forward_pre_hook(count))
        result = executor.run(features, noises, deadline_monotonic=deadline, cancelled=cancelled, build_graph=False)
        require(counts == dict(reference=800, candidate=800), 'Complete new endpoint field counts required')
        require(not result['build_graph'] and all(not result[k].requires_grad for k in
                ('reference_committed', 'candidate_committed')), 'No retained development graph')
        require(_tree_hash(features) == conditions_hash
                and _tree_hash([dict(initial=n.initial, prefix=n.prefix) for n in noises]) == noise_hash_before,
                'Capture mutated condition/noise')
        require(_tree_hash(dict(executor.residual.state_dict())) == head_hash, 'Capture changed residual')
        arrays = {name: result[name].detach().cpu().numpy().copy()
                  for name in ('reference_committed', 'candidate_committed')}
        for i in range(4):
            for track in ('reference', 'candidate'):
                arrays[f'{track}_window_{i}'] = result[track+'_windows'][i].detach().cpu().numpy().copy()
                prefix = result[track+'_prefix_history'][i]
                arrays[f'{track}_prefix_{i}'] = prefix['gt'].detach().cpu().numpy().copy()
                arrays[f'{track}_mask_{i}'] = prefix['outpainting_mask'].detach().cpu().numpy().copy()
            for kind in ('initial', 'prefix'):
                arrays[f'noise_{kind}_{i}'] = getattr(noises[i], kind).detach().cpu().numpy().copy()
        protection = _verify_arrays(arrays, np)
        require(result['counts']['stage_protected_values'] == 4*200*34*168
                and result['counts']['history_protected_values'] == protection['history_values_recomputed']
                and result['counts']['committed_protected_values'] == protection['committed_values_recomputed'],
                'Observed live stage/history/commit protection coverage')
        require(time.monotonic() < deadline, 'Deadline before new capture export')
        with (out/'arrays_v1.npz').open('xb') as f:
            np.savez(f, **arrays)
        manifest = dict(schema='c010_es_control_endpoint_capture_v1', protocol_sha256=PROTOCOL_SHA256,
            origin='prospective_capture', recipe=task.recipe, identity=dict(identity), endpoint_update=8,
            status='COMPLETE_CAPTURE_NOT_QUALITY_PASS', arrays_binding=binding(out/'arrays_v1.npz'),
            conditions_sha256=conditions_hash, noise_sha256=noise_digest(arrays), residual_sha256=head_hash,
            executor_counts=dict(result['counts']), recomputed_protection=protection,
            protected_values_equal=protection['protected_values_equal'], actual_fields=1600,
            labels_read_by_capture=0, optimizer_updates_by_capture=0,
            runtime_admission_or_quality_certificate=False)
        ledger.check()
        save(out/'manifest_v1.json', manifest)
        return manifest
    except BaseException as exc:
        save(out/'failure_v1.json', dict(status='CAPTURE_INCOMPLETE_NOT_SCOREABLE',
             error_type=type(exc).__name__, message=str(exc), attempted_fields=counts))
        raise
    finally:
        for hook in hooks:
            hook.remove()
        arrays = None


def score_captures(manifests, *, load_labels, check_budget):
    """Dedicated CPU process; recompute raw protection, noise and physical metrics.

    load_labels receives the exact source+seed identity; caller verifies file
    bindings and returns the existing prospective label object. This adapter
    does not invent runtime or observed stage comparison receipts.
    """
    import sys
    require(not any(n.split('.')[0] in ('models', 'trainers') for n in sys.modules),
            'Separate CPU scoring process required')
    import numpy as np
    from utils.c010_arm_screen_metrics import produce
    from utils.c010_arm_zero_update_pipeline import _read_capture_arrays, _verify_arrays
    result = {recipe: [] for recipe in RECIPES}
    for manifest in manifests:
        check_budget()
        require(manifest['schema'] == 'c010_es_control_endpoint_capture_v1'
                and manifest['protocol_sha256'] == PROTOCOL_SHA256
                and manifest['status'] == 'COMPLETE_CAPTURE_NOT_QUALITY_PASS'
                and manifest['origin'] == 'prospective_capture', 'Complete new capture required')
        require(manifest['recipe'] in RECIPES and manifest['endpoint_update'] == 8, 'Fixed recipe endpoint')
        require(manifest['actual_fields'] == 1600, 'Complete capture forward count')
        require(manifest['labels_read_by_capture'] == 0 and manifest['optimizer_updates_by_capture'] == 0,
                'Capture must not read labels or update the head')
        b = manifest['arrays_binding']
        require(binding(b['path']) == b, 'Capture file changed')
        arrays = _read_capture_arrays(b['path'], np)
        protection = _verify_arrays(arrays, np)
        require(protection == manifest['recomputed_protection'] and protection['protected_values_equal'],
                'Recomputed raw protection mismatch')
        require(noise_digest(arrays) == manifest['noise_sha256'], 'Recomputed noise mismatch')
        label = load_labels(dict(manifest['identity']))
        require(label['schema'] == 'c010_arm_zero_update_labels_v1' and label['origin'] == 'prospective_capture'
                and label['identity'] == manifest['identity'], 'Exact prospective development label identity')
        scores = {}
        for name, track in (('baseline', 'reference'), ('candidate', 'candidate')):
            scores[name] = produce(arrays[track+'_committed'][0], np.asarray(label['target']),
                {k: np.asarray(v) for k, v in label['statistics'].items()}, label['source'],
                conditions_sha256=manifest['conditions_sha256'], noise_sha256=manifest['noise_sha256'])
        counts = manifest['executor_counts']
        require(counts['stage_protected_values'] == 4*200*34*168,
                'Complete live stage coverage required; stage tensors are not archived')
        result[manifest['recipe']].append(dict(**manifest['identity'], endpoint_update=8,
             protected_values_equal=protection['protected_values_equal'], protected_coverage=dict(
                 committed=60*168, history=3*20*168, stages=counts['stage_protected_values']), **scores))
        del arrays
        check_budget()
    return result
