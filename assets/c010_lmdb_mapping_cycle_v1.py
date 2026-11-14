"""Fixed read-count LMDB lifetime; changes no records, RNG or tensor transforms."""
READS_PER_MAPPING = 4096


def training_dataset_with_bounded_mapping(original):
    class BoundedMappingDataset(original):
        def __getitem__(self, index):
            if self.loader_type != 'train':
                return super().__getitem__(index)
            reads = getattr(self, '_c010_mapping_reads', 0)
            if reads == READS_PER_MAPPING:
                environment = getattr(self, 'lmdb_env', None)
                if environment is not None:
                    # The preceding __getitem__ has returned: no transaction
                    # or LMDB memoryview may escape the original dataset API.
                    environment.close()
                    self.lmdb_env = None
                self._c010_mapping_cycles = getattr(self, '_c010_mapping_cycles', 0)+1
                reads = 0
            value = super().__getitem__(index)
            self._c010_mapping_reads = reads+1
            return value

    BoundedMappingDataset.__name__ = original.__name__+'C010BoundedMapping'
    return BoundedMappingDataset
