"""Reset only training LMDB lifetime state before either paired arm."""
def reset_training_mapping_for_arm(dataset, arm):
    if arm not in ('A_nine', 'B_four') or dataset.loader_type != 'train':
        raise RuntimeError('Mapping reset requires a named paired training arm')
    environment = getattr(dataset, 'lmdb_env', None)
    before = dict(reads=getattr(dataset, '_c010_mapping_reads', 0),
                  cycles=getattr(dataset, '_c010_mapping_cycles', 0),
                  environment_present=environment is not None)
    if environment is not None:
        environment.close()
        dataset.lmdb_env = None
    dataset._c010_mapping_reads = 0
    dataset._c010_mapping_cycles = 0
    return dict(arm=arm, before=before, after=dict(reads=0, cycles=0, environment_present=False))
