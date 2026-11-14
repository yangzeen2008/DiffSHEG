"""Audit the source boundary between a generated warm window and its commit."""
import ast
import json
from pathlib import Path
import time

from assets import c010_e9_real_warm_larm_exit_vector_distance as vec


ROOT, CURRENT = vec.ROOT, vec.CURRENT
SOURCE = ROOT / 'logs/c010_fm_e9_larm_tail_moment_bound_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '5e1d6d0ad1653fde247b5acc716e043a74b16d5eb9b6c771c8e92d3c08b78926'
OUT = ROOT / 'logs/c010_fm_e9_larm_output_observability_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_OUTPUT_ADAPTIVE_OBSERVABILITY'
LIMIT = 30
PATHS = (
    'trainers/ddpm_beat_trainer.py', 'models/flow_matching.py', 'utils/window_stitching.py',
    'assets/c010_e9_rhand_history_meta_reentry.py', 'assets/c010_e9_rhand_history_factorial.py',
    'assets/c010_e9_tail_order_local.py',
)


def save(name, value):
    with (OUT / name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


def read(binding):
    return json.loads(vec.bound(binding))


def find(source, statements, within=None):
    body = ast.parse(source)
    if within is not None:
        body, = [node for node in ast.walk(body) if isinstance(node, ast.FunctionDef) and node.name == within]
    lines = []
    for statement in statements:
        tree, = ast.parse(statement).body
        expected = ast.dump(tree, include_attributes=False)
        matches = [node.lineno for node in ast.walk(body)
                   if isinstance(node, type(tree)) and ast.dump(node, include_attributes=False) == expected]
        assert matches, statement
        lines.append(matches)
    return lines


def audit(sources, completed, readiness, right, claim, run_base):
    trainer, sampler, stitching, history, partition, native = (sources[path] for path in PATHS)
    caller = find(trainer, (
        'continued = make_prefix_inpaint(motions, outputs, self.opt.overlap_len, lookahead_frames=lookahead_frames)',
        'outputs = self.generate_batch(audio_emb, p_id, self.opt.net_dim_pose, add_cond, inpaint_dict)',
        'out_motions.append(outputs_np[:, :commit_end])',
        'out_motions = np.concatenate(out_motions, 1)[:, :real_frame_count]',
    ))
    assert any(a < b < c < d for a in caller[0] for b in caller[1] for c in caller[2] for d in caller[3])
    sampler_lines = find(sampler, (
        'img = torch.randn(*shape, device=device)', 'noise_for_gt = torch.randn_like(gt) if gt is not None else None',
        'k1 = _velocity_inpaint(img, t_curr)',
        'k2 = _velocity_inpaint(_apply_inpaint(img + 0.5*d_t*k1, t_curr + 0.5*d_t), t_curr + 0.5*d_t)',
        'k3 = _velocity_inpaint(_apply_inpaint(img + 0.5*d_t*k2, t_curr + 0.5*d_t), t_curr + 0.5*d_t)',
        'k4 = _velocity_inpaint(_apply_inpaint(img + d_t*k3, t_next), t_next)',
        'img = torch.where(mask, gt, img)', 'img = self._repair_axis_angle_output(img, mask)', 'return img',
    ), 'sample_with_inpaint')
    assert [v[0] for v in sampler_lines] == sorted(v[0] for v in sampler_lines)
    commit_lines = find(stitching, ('return size - lookahead_frames if final else step',), 'inference_commit_end')
    prefix_lines = find(stitching, ('source_end = previous_output.shape[1] - lookahead',
        'source_start = source_end - overlap', 'known[:, :overlap] = previous_output[:, source_start:source_end].to(template)'), 'make_prefix_inpaint')
    history_lines = find(history, (
        'context = torch.zeros((1, 34, 192), device=device)',
        'context[:, :20] = torch.from_numpy(history).to(device) if window == 1 else previous[:, 10:30]',
        'previous = sampler.sample_with_inpaint(model, (1, 34, 192), kwargs, condition, False, device)',
        'pieces.append(previous[0,20:30].cpu().numpy().copy())',
    ))
    native_lines = find(native, ('context[:, :20] = previous[:, 10:30]', 'pieces.append(previous[0, 20 if window else 0:30].cpu().numpy().copy())'))
    partition_lines = find(partition, ('baseline = data["baseline"][10:30]', 'changed = first[10:30]',
        'mixed[:, RIGHT] = changed[:, RIGHT]'), 'mixed_history')
    assert claim['rk4_steps'] == 50 and claim['right_channels'] == [9, 21] and claim['history_frame_indices'] == [10, 30]
    assert completed['complete_new_captures'] == 1 and right['fields'] == 600 and right['case'] == claim['case']
    assert right['arm'] == 'right_history' and len(right['draws']) == 3 and all(len(draws) == 2 for draws in right['draws'])
    assert completed['right_history_capture'] == readiness['carried_right']
    assert run_base['diagnostic_capture_bindings']['04000']['bytes'] == completed['right_history_capture']['bytes']
    local_edit = list(range(20, 23))
    global_window_start = 10
    next_history_start = 10
    next_history_end = 30
    mapped = [i-next_history_start for i in local_edit if next_history_start <= i < next_history_end]
    stage_fields = len(sampler_lines[2:6])*claim['rk4_steps']
    checks = dict(factual_ten_available=next_history_end-20 == 10 and history_lines[2][0] < history_lines[3][0],
                  alternative_native_history_available=False, next_prefix_uses_edited_frames=len(mapped) == len(local_edit))
    return dict(checks=checks, source_lines=dict(trainer=caller, sampler=sampler_lines, commit=commit_lines, prefix=prefix_lines,
                    history=history_lines, native=native_lines, partition=partition_lines),
        first_warm=dict(local_known=[0,20], local_commit=[20,30], local_uncommitted=[30,34],
            global_commit=[30,40], edited_global=[global_window_start+i for i in local_edit],
            edited_next_prefix_indices=mapped),
        additional_fields=dict(output_edit_and_fk=0, one_alternative_window=stage_fields,
            construct_two_histories_from_one_earlier_nominal_window=2*stage_fields,
            one_edited_next_window_with_verified_native_control=stage_fields,
            paired_next_windows_without_control=2*stage_fields, one_alternative_three_window_suffix=3*stage_fields),
        stop_carried=completed['stop'], baseline_oracle=run_base['diagnostic_capture_bindings']['04000'],
        factual_capture=completed['right_history_capture'],
        hypothesis_supported=checks == dict(factual_ten_available=True, alternative_native_history_available=False, next_prefix_uses_edited_frames=True))


def main():
    started = time.monotonic()
    raw = SOURCE.read_bytes()
    assert vec.sha(raw) == SOURCE_SHA
    state = json.loads(raw)
    assert vec.sha(CURRENT.read_bytes()) == state['current_sha256'] and state['next_single_unit'] == UNIT and not state['active_run']
    source_bytes = {path: (ROOT/path).read_bytes() for path in PATHS}
    OUT.mkdir(exist_ok=False)
    save('claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=vec.sha(Path(__file__).read_bytes()), source_sha256s={path: vec.sha(raw) for path, raw in source_bytes.items()},
        controls=['native rolling window', 'v845 right-arm history capture', 'v839 complete-baseline-history oracle'],
        hypothesis='Ten factual frames are available before commit, one native stream does not supply an alternate history, and the next prefix reuses all three edited frames.',
        costs=['source order, frame mapping, minimum additional field calls by scope', 'inherited physical and quality costs'],
        limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Source, binding, indexing or time failure. Preserve STOP.'))
    try:
        for key in vec.INHERITED:
            vec.bound(state[key])
        states = {903: state}
        for version in range(902, 838, -1):
            states[version] = read(states[version+1]['source_state'])
        completed = states[845]
        result = audit({key: value.decode('utf8') for key, value in source_bytes.items()}, completed, states[848],
                       read(completed['right_history_receipt']), read(completed['claim']), states[839])
        elapsed = time.monotonic()-started
        assert elapsed <= LIMIT
        save('result.json', dict(status='COMPLETE_LARM_OUTPUT_ADAPTIVE_OBSERVABILITY', **result,
            seconds=round(elapsed, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        save('STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
