"""Exclusive native resource metadata publication with original Job custody.

The canonical actual Monitor fixes the one worker journal directory and the
original full900/export budget. Frozen v1 same-handle write/fsync/publication
logic is reused with native os/time operations only. This resource-only
adapter permits one native_observation.json; model arrays, reference windows
and chains are rejected before any action or import. A durable metadata file
does not issue GPU, model or scientific reference authority.
Replacement arguments and instance readers are forbidden. Trusted os/time
module globals are not a sandbox boundary against hostile monkeypatching.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import time
import weakref

from assets import development_sampling_job_support_v1 as frozen
from assets import development_sampling_live_monitor_v6 as live

SCHEMA = 'development_sampling_live_journal_v3'
PUBLICATION_NAME = 'native_observation.json'
JobSupportError = frozen.JobSupportError
require = frozen.require
_JOURNALS = weakref.WeakKeyDictionary()
_FALSE_AUTHORITY_FIELDS = ('model_execution_authorized', 'gpu_execution_authorized',
    'gpu_capability_issued', 'reference_authority_issued', 'actual_ready',
    'execution_ready', 'scientific_completion', 'training_authorized')


class Journal(frozen.Journal):
    def __init__(self, monitor):
        require(type(self) is Journal, 'Exact canonical native metadata Journal constructor required')
        observer = live.require_monitor(monitor)
        require(observer.root == live.ROOT and observer.caps == live.CAPS
                and observer.descriptor == monitor.descriptor,
                'Original canonical native Monitor caps and clock required')
        self.monitor = monitor
        self.mode = 'reference'  # Frozen storage bookkeeping, never scheduler permission.
        self.directory = Path(observer.journal_directory).absolute()
        require(self.directory == observer.journal_directory
                and self.directory.name == 'worker_journal'
                and self.directory.parent.parent == live.ROOT / 'logs',
                'One fixed original native session worker journal required')
        self.paths = {}
        self.publications = []
        self.window_count = 0
        self.chain_count = 0
        self.active_window = None
        self.window_records = []
        self.chain_records = []
        self.last_chain_window_count = 0
        self.monitor.check('journal_directory_before')
        if not self.directory.exists():
            require(self.directory.parent.is_dir(), 'Existing plain parent directory required')
            frozen._plain_info(self.directory.parent, directory=True)
            self.monitor.action('journal_directory_create', lambda: self.directory.mkdir())
        self.directory_identity = frozen._identity(frozen._plain_info(self.directory, directory=True))
        require(not any(self.directory.iterdir()),
                'Fresh empty journal directory; no task resumption/retry')
        _JOURNALS[self] = (monitor, observer, self.directory, copy.deepcopy(self.directory_identity))
        self.monitor.check('journal_directory_after')

    @property
    def fixture_only(self):
        return False

    @property
    def io_writer(self):
        return os.write

    @property
    def io_fsync(self):
        return os.fsync

    @property
    def io_open(self):
        return os.open

    @property
    def sleep(self):
        return time.sleep

    @property
    def windows(self):
        return os.name == 'nt'

    def _require_registered(self):
        """Pure gate before encoding, callbacks, I/O, and metadata receipts."""
        require(type(self) is Journal and self in _JOURNALS,
                'Exact locally registered native metadata Journal required')
        row = _JOURNALS[self]
        monitor, observer, directory, identity = row
        require(self.monitor is monitor and self.directory == directory
                and self.directory_identity == identity,
                'Original native Monitor and fixed journal directory cannot change')
        original = live.Monitor._require_registered(monitor)
        require(original[1] is observer, 'The original canonical native observer is retained')
        return row

    def _directory_check(self):
        monitor, observer, directory, identity = Journal._require_registered(self)
        require(live.require_monitor(monitor) is observer
                and observer.journal_directory == directory,
                'Original actual native observer and journal directory remain live')
        return super()._directory_check()

    def json(self, name, value):
        Journal._require_registered(self)
        require(type(name) is str and name == PUBLICATION_NAME and type(value) is dict,
                'One bounded native observation metadata publication required')
        for field in _FALSE_AUTHORITY_FIELDS:
            require(field not in value or value[field] is False,
                    'Native resource metadata cannot claim execution/reference authority')
        metadata = dict(value, publication_scope='NATIVE_RESOURCE_METADATA_ONLY',
            native_resource_only=True, native_resource_ready=True,
            cuda_observed=False, model_calls=0, optimizer_updates=0, arrays_decoded=False,
            **{field: False for field in _FALSE_AUTHORITY_FIELDS})
        return super().json(name, metadata)

    def publish(self, name, payload):
        Journal._require_registered(self)
        require(type(name) is str and name == PUBLICATION_NAME,
                'Only the fixed native observation metadata basename may be published')
        require(type(payload) is bytes and 0 < len(payload) <= frozen.MAX_JSON_BYTES,
                'Bounded JSON metadata bytes required')
        try:
            value = json.loads(payload.decode('utf8'))
        except (UnicodeDecodeError, ValueError) as error:
            raise JobSupportError('Native resource Journal publishes JSON metadata only') from error
        require(type(value) is dict and payload == (frozen.canonical(value) + '\n').encode('utf8')
                and value.get('schema') == frozen.SCHEMA and value.get('fixture_only') is False
                and value.get('publication_scope') == 'NATIVE_RESOURCE_METADATA_ONLY'
                and value.get('native_resource_only') is True
                and value.get('native_resource_ready') is True
                and value.get('cuda_observed') is False
                and value.get('model_calls') == 0 and type(value.get('model_calls')) is int
                and value.get('optimizer_updates') == 0 and type(value.get('optimizer_updates')) is int
                and value.get('arrays_decoded') is False
                and all(value.get(field) is False for field in _FALSE_AUTHORITY_FIELDS),
                'Fixed native resource metadata scope and false authority fields required')
        return super().publish(name, payload)

    def array(self, name, arrays):
        raise JobSupportError('Native resource-only Journal grants no scientific array publication')

    def begin_window(self, metadata):
        raise JobSupportError('Native resource-only Journal grants no scientific window execution')

    def complete_window(self, number, array, metadata, seconds, calls):
        raise JobSupportError('Native resource-only Journal grants no scientific window completion')

    def complete_chain(self, row, windows):
        raise JobSupportError('Native resource-only Journal grants no scientific chain completion')

    def receipt(self):
        Journal._require_registered(self)
        value = super().receipt()
        value.update(schema=SCHEMA, storage_implementation_schema=frozen.SCHEMA,
            fixture_only=False, native_resource_only=True, native_resource_ready=True,
            metadata_publication_name=PUBLICATION_NAME,
            model_execution_authorized=False, gpu_execution_authorized=False,
            execution_ready=False, actual_ready=False, reference_authority_issued=False,
            gpu_capability_issued=False, scientific_completion=False,
            model_calls=0, optimizer_updates=0, arrays_decoded=False,
            native_os_io_only=True, substituted_io_allowed=False,
            cuda_observed=False, parent_cleanup_verified=False, training_authorized=False)
        return value


def build_live_journal(monitor):
    return Journal(monitor)


def describe():
    return dict(schema=SCHEMA, status='DESCRIBE_ONLY_NO_IO',
        canonical_actual_monitor_required=True, original_fixed_native_directory_required=True,
        resource_caps=dict(live.CAPS), parent_seal_reservation_bytes=live.PARENT_SEAL_RESERVATION_BYTES,
        metadata_publication_name=PUBLICATION_NAME, native_os_io_only=True,
        substituted_io_allowed=False, native_resource_ready=False, native_resource_only=True,
        model_execution_authorized=False, gpu_execution_authorized=False,
        actual_ready=False, execution_ready=False, reference_authority_issued=False,
        gpu_capability_issued=False, scientific_completion=False,
        arrays_decoded=False, model_calls=0, optimizer_updates=0,
        native_calls=0, process_launches=0, training_authorized=False)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in ([], ['--describe']):
        return 2
    print(json.dumps(describe(), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
