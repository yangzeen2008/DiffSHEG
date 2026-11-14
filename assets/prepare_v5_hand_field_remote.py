"""Build the explicitly bounded E140 server execution variant; no GPU work."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def replace(text, old, new):
    assert text.count(old) == 1, (old[:100], text.count(old))
    return text.replace(old, new)


def main():
    source = (ROOT/'assets/run_v5_hand_field_preservation_v4.py').read_text()
    source = source.replace('hand_field_preservation_v4', 'hand_field_preservation_remote_v1')
    source = source.replace("+label+'_v4'", "+label+'_remote_v1'")
    source = replace(source, 'TRAIN_SECONDS, EVAL_SECONDS, TOTAL_SECONDS = 1800, 900, 3461',
                     'TRAIN_SECONDS, EVAL_SECONDS, TOTAL_SECONDS = 1800, 900, 4200')
    source = source.replace("'max_cuda_allocated_mib': 8192", "'max_cuda_allocated_mib': 24576")
    source = replace(source, 'def prepare():', "def prepare():\n    input_receipt = json.loads((ROOT/'remote_input_verification.json').read_text())\n    assert input_receipt['status'] == 'PASS_HASH_VERIFIED'")
    source = replace(source, "    protocol['runtime'] = {'python':sys.executable,'torch':torch.__version__,'cuda_build':torch.version.cuda}", "    protocol['runtime'] = {'python':sys.executable,'torch':torch.__version__,'cuda_build':torch.version.cuda}\n    protocol['remote_input_verification'] = input_receipt\n    protocol['remote_input_verification_sha256'] = digest(ROOT/'remote_input_verification.json')")
    source = replace(source, "    assert sources() == protocol['source_hashes']\n", "    assert sources() == protocol['source_hashes']\n    assert digest(ROOT/'remote_input_verification.json') == protocol['remote_input_verification_sha256']\n")
    source = replace(source, "    write('protocol.json', protocol)", """    for key in ('memory_execution_repair', 'probe_state_repair'):
        protocol.pop(key, None)
    protocol.update(
        authorization='User supplied the larger server to continue the previously authorized single five-epoch E140 trial. Resource admission restarted on the server; no additional strategy, long run, or sealed confirmation.',
        remote_execution={'gpu':'RTX4090 48GiB', 'allocation_cap_mib':24576,
            'allocator_fraction':0.60, 'minimum_free_gib':32,
            'teacher':'unchanged v4 CPU offload', 'precision':'FP32, TF32 off',
            'training_cap_seconds':1800, 'each_model_eval_cap_seconds':900,
            'whole_run_cap_seconds':4200,
            'prior_local_attempts':'Preserved as resource failures, not candidate quality evidence.'},
        smoke='One discarded same-server E138 isolated base update, then one discarded preservation update: clipped gradients and base losses must match exactly and initial auxiliary must be zero. Positive auxiliary derivative after update and immutable teacher. Reload E9 before the retained five epochs.',
        baseline_replay='Fifteen E9 windows compared with archived local arrays diagnostically only. Cross-GPU equality is not assumed. Model/full Adam must remain exact; all200 E9 windows regenerated on the same server for every gate.',
        evaluation='Generate fresh same-server E9 and candidate, each known100 teacher+rolling, identical RK4/50, seeds and pure output. Archived E095/E138 outputs are historical descriptive comparisons across hardware, not a matched causal control for the new term.',
        evaluation_batch_note='400 newly generated scored windows plus15 diagnostic replay windows. Two discarded smoke updates; retained training remains755 updates and192340 sample visits.',
        implementation_boundary='Only resource/runtime evidence changes. Same parent, objective, coefficient, full data, order, batch128/accum2, optimizer isolation and quality gates. No cross-hardware bitwise requirement; same-server initial gradient and facial equality remain exact.',
        stop='Nonfinite/source/cache/state mismatch/OOM/time cap stops and retains receipts. No automatic resume, extra epochs, coefficient tuning, or sealed confirmation.')
    write('protocol.json', protocol)""")
    source = replace(source, 'def restore(cfg, label, lr, dataset, protocol):',
                     'def restore(cfg, label, lr, dataset, protocol, preserve=True):')
    source = replace(source, '    teacher = hand_field.install(trainer)',
                     '    if not preserve:\n        return trainer\n    teacher = hand_field.install(trainer)')
    source = replace(source, '            np.testing.assert_array_equal(observed,expected)',
                     '            assert np.isfinite(observed).all()')
    source = replace(source, "                np.testing.assert_array_equal(observed,archived['rolling'][:,0])\n", '')
    source = replace(source, "'max_abs_difference':0.0", "'max_abs_difference':float(np.max(np.abs(observed-expected))), 'exact':bool(np.array_equal(observed,expected))")
    source = source.replace("'PASS_EXACT','model_adam_unchanged'", "'PASS_RUNTIME_CHECK','model_adam_unchanged'")
    source = source.replace(' > 8192:', ' > 24576:')
    source = source.replace(">= 8*1024**3, 'Need 8GiB GPU headroom'", ">= 32*1024**3, 'Need 32GiB GPU headroom'")
    source = source.replace('set_per_process_memory_fraction(0.67)', 'set_per_process_memory_fraction(0.60)')
    source = replace(source, "        status('RESTORE_SMOKE')", """        status('SAME_SERVER_BASE_GRADIENT_CONTROL')
        control = restore(cfg, 'base_smoke', BRANCHES['gesture_only'], train, protocol, preserve=False)
        control.epoch = 10
        control_grad = {}
        original_step = control.opt_encoder.step
        def control_step(*args, **kwargs):
            control_grad['clipped_gradient_sha256'] = nested_hash({n:v.grad for n,v in control.encoder.named_parameters()})
            return original_step(*args, **kwargs)
        control.opt_encoder.step = control_step
        control_logs = []
        for i, batch in enumerate(smoke_batches):
            seed(TRAIN_SEED+10000+i); feed(control, batch)
            div, step = accumulation_batch_plan(i, 38468, 128, 2, len(batch['id']))
            control_logs.append(control.update(loss_divisor=div, step_optimizer=step))
            check()
        finite_state(control)
        write('base_smoke_isolation.json', verify_isolation(control, 1511))
        write('base_smoke.json', {'status':'PASS_DISCARDED', 'losses':control_logs, **control_grad})
        del control, original_step, control_step
        gc.collect(); torch.cuda.empty_cache()
        status('RESTORE_SMOKE')""")
    source = replace(source,
        "assert target['clipped_gradient_sha256'] == json.loads((PAIRED/'smoke.json').read_text())['clipped_gradient_sha256'], 'E095 first gradient mismatch BEFORE update'",
        "assert target['clipped_gradient_sha256'] == json.loads((OUT/'base_smoke.json').read_text())['clipped_gradient_sha256'], 'Same-server base gradient mismatch BEFORE update'")
    source = replace(source, "        assert all(row['loss_hand_field_preservation']==0.0 for row in smoke_logs)",
        """        assert all(row['loss_hand_field_preservation']==0.0 for row in smoke_logs)
        for new, old in zip(smoke_logs, control_logs):
            assert {k:v for k,v in new.items() if k!='loss_hand_field_preservation'} == old""")
    start = source.index("        assert json.loads((OUT/'parent_replay.json').read_text())['status'] == 'PASS_EXACT'")
    end = source.index("            status('RESTORING_EVALUATION', branch=label)", start)
    source = source[:start] + """        assert json.loads((OUT/'parent_replay.json').read_text())['status'] == 'PASS_RUNTIME_CHECK'
        eval_reports = {}
        eval_models = [('e9', PARENT)] + [(k, Path(v['path'])) for k,v in endpoints.items()]
        for label, checkpoint in eval_models:
""" + source[end:]
    source = replace(source, "assert nested_hash(trainer.encoder.state_dict()) == endpoints[label]['model_sha256']",
        "assert nested_hash(trainer.encoder.state_dict()) == (protocol['parent_model_sha256'] if label=='e9' else endpoints[label]['model_sha256'])")
    source = replace(source, "'new_endpoint_windows':200,'parent_replay_windows':15,'reused_baseline_windows':200,",
        "'new_endpoint_windows':200,'parent_replay_windows':15,'new_baseline_windows':200,'reused_baseline_windows':0,")
    # Keep hash-bound source snapshots self-contained, including this generator.
    source = replace(source, "ROOT/'assets/probe_local_v5_gradients.py', ROOT/'assets/train_local_v5_paired_short.py']",
        "ROOT/'assets/probe_local_v5_gradients.py', ROOT/'assets/train_local_v5_paired_short.py', ROOT/'assets/prepare_v5_hand_field_remote.py', ROOT/'assets/probe_local_prefix_modalities.py', ROOT/'assets/verify_v5_remote_inputs.py']")
    destination=ROOT/'assets/run_v5_hand_field_preservation_remote_v1.py'
    with destination.open('x',encoding='utf-8',newline='\n') as f: f.write(source)
    analyzer=(ROOT/'assets/analyze_v5_hand_field_preservation_v4.py').read_text()
    analyzer=analyzer.replace('run_v5_hand_field_preservation_v4','run_v5_hand_field_preservation_remote_v1')
    analyzer=analyzer.replace("read(r.PAIRED/'smoke.json')", "read(r.OUT/'base_smoke.json')")
    analyzer=replace(analyzer, "read(r.OUT/'parent_replay.json')['status'] == 'PASS_EXACT'", "read(r.OUT/'parent_replay.json')['status'] == 'PASS_RUNTIME_CHECK'")
    analyzer=replace(analyzer, "'new_endpoint_windows':200,'reused_output_windows':600", "'new_endpoint_windows':200,'new_baseline_windows':200,'reused_output_windows':400")
    analyzer=replace(analyzer, "'scope':'Known100,", "'archived_comparison_scope':'E095/E138 are cross-hardware historical references; no fresh five-epoch E138 control was trained.',\n        'scope':'Known100,")
    with (ROOT/'assets/analyze_v5_hand_field_preservation_remote_v1.py').open('x',encoding='utf-8',newline='\n') as f: f.write(analyzer)
    print('REMOTE_VARIANT_CREATED')


if __name__=='__main__':
    main()
