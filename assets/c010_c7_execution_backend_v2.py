"""Default-closed C7 source chain with exact-hash archived-helper seam."""
from assets.c010_c7_execution_backend_v1 import OwnedBackend as PreviousBackend
from assets.c010_c7_archive_namespace_v1 import install_archive
from assets.c010_lmdb_mapping_cycle_v1 import training_dataset_with_bounded_mapping


class OwnedBackend(PreviousBackend):
    def _install_archive(self):
        install_archive(self)
        self.Dataset=training_dataset_with_bounded_mapping(self.Dataset)
