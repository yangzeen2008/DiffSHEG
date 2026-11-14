"""Read-only CPU verification of saved E092 checkpoints, pairing and cached metrics."""
import json
from pathlib import Path
import types
import run_v5_memorization_lr_pair as p


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    report = load(p.OUT/'report.json')
    protocol = load(p.OUT/'protocol.json')
    assert report['status'] == 'PAIRED_LR_COMPLETE_NOT_PRODUCTION'
    assert report['seconds'] <= p.TOTAL_SECONDS
    assert p.sources() == protocol['source_hashes']
    assert p.b.digest(p.PARENT/'final_benchmark.tar') == protocol['parent_checkpoint_sha256']
    bank = dict(p.np.load(p.OUT/'control/data.npz', allow_pickle=False))
    configs, checks = {}, {}
    for name, lr in p.BRANCHES.items():
        directory = p.OUT/name
        branch = report['branches'][name]
        assert branch['seconds'] <= p.BRANCH_SECONDS and branch['training_seconds'] <= p.TRAIN_SECONDS
        assert p.b.digest(directory/'data.npz') == protocol['data_sha256']
        assert p.b.digest(directory/'final_benchmark.tar') == branch['checkpoint_sha256']
        checkpoint = p.torch.load(str(directory/'final_benchmark.tar'), map_location='cpu', mmap=True)
        assert checkpoint['step'] == p.END and checkpoint['branch'] == name
        assert checkpoint['scope'] == 'MEMORIZATION_LR_PAIR_NOT_PRODUCTION'
        assert checkpoint['protocol_sha256'] == p.b.digest(p.OUT/'protocol.json')
        assert checkpoint['source_hashes'] == protocol['source_hashes']
        assert p.b.state_hash(types.SimpleNamespace(state_dict=lambda: checkpoint['encoder'])) == branch['final_state_sha256']
        assert p.c.nested_hash(checkpoint['opt_encoder']) == branch['final_adam_sha256']
        assert {int(state['step']) for state in checkpoint['opt_encoder']['state'].values()} == {p.END}
        assert {group['lr'] for group in checkpoint['opt_encoder']['param_groups']} == {lr}
        configs[name] = checkpoint['config']
        assert configs[name] == load(directory/'effective_config.json')
        resume = load(directory/'resume_check.json')
        if name == 'low_lr':
            first = load(p.OUT/'control/resume_check.json')
            assert resume == first
        del checkpoint
        count = 0
        for split, key in [('seen', 'seen'), ('heldout_train', 'heldout')]:
            with p.np.load(directory/f'{split}_step{p.END}_outputs.npz', allow_pickle=False) as output:
                if name == 'low_lr':
                    with p.np.load(p.OUT/'control'/f'{split}_step{p.END}_outputs.npz', allow_pickle=False) as control:
                        p.np.testing.assert_array_equal(output['target'], control['target'])
                for case in branch[key]['cases']:
                    metrics = p.b.score(output[f"{case['mode']}_{case['seed']}"][:, case['chain']],
                                        output['target'][:, case['chain']], bank)
                    assert metrics['pass'] == case['metrics']['pass']
                    keys = [k for k in metrics if k != 'pass']
                    p.np.testing.assert_allclose([metrics[k] for k in keys],
                        [case['metrics'][k] for k in keys], rtol=1e-12, atol=1e-12)
                    count += 1
        checks[name] = {'saved_model_and_adam_hashes_match': True, 'adam_step': p.END,
                        'metrics_recomputed_from_cached_outputs': count, 'lr': lr}
    differences = [k for k in configs['control'] if configs['control'][k] != configs['low_lr'][k]]
    assert differences == ['lr']
    results = {'passed': True, 'cpu_only': True, 'additional_updates_or_sampling': 0,
               'branches': checks, 'runtime_config_differences': differences,
               'matching_parent_restore_and_probe_checks': True, 'within_frozen_budgets': True,
               'source_unchanged': True,
               'verifier_sha256': p.b.digest(__file__)}
    p.write_json(p.OUT, 'verification.json', results)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
