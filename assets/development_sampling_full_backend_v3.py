"""Full backend factory with captured inference source and frozen owned cleanup.

The current concrete v3 admission gate still refuses. This module issues no
GPU/reference authority and cannot create the missing actual Monitor. Future
require_job_capability calls must validate the same admitted live token
idempotently, returning its original permission object after entry consumption;
this factory does not consume a second entry or renew an owner lifetime.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

from assets import development_sampling_full_backend_v1 as frozen
from assets import development_sampling_full_backend_v2 as owned

ROOT = Path(__file__).absolute().parents[1]
SCHEMA = 'development_sampling_full_backend_v3'


def build_real_backend(capability, bank, monitor, *, root=ROOT):
    from assets import development_sampling_job_admission_v3 as admission
    permission = admission.require_job_capability(capability)
    frozen.require(type(capability) is admission.JobAdmissionCapability
                   and type(permission) is dict,
                   'Concrete registered full Job capability required')
    frozen.require(Path(root).absolute() == ROOT,
                   'Actual full backend requires the canonical current workspace root')
    from assets.development_sampling_live_monitor_v3 import Monitor
    frozen.require(type(monitor) is Monitor and monitor.fixture_only is False,
                   'Canonical admitted full live Monitor required')
    from assets import probe_development_sampling_source_cost_v7 as cold
    from assets.development_sampling_source_bound_cold_backend_v1 import SourceBoundColdBackend
    root = Path(root)
    cold.verify_model_material(permission['material'], root=root,
        check=lambda: monitor.check('full_material:before'))
    core = SourceBoundColdBackend(capability)
    frozen.require(core.permission is permission,
                   'Factory and initializer must retain the original admitted permission')
    backend = object.__new__(owned._FullTorchBackend)
    try:
        backend.__init__(core, permission, bank, monitor, root=root)
        cold.verify_model_material(permission['material'], root=root,
            check=lambda: monitor.check('full_material:after'))
        backend.inference_source_binding_candidate = core.source_session_receipt()
        return backend
    except BaseException as failure:
        try:
            owned._cleanup_failed_initialization(backend, core, monitor, bank, failure)
        except BaseException as secondary:
            # Frozen cleanup may fail while recording or performing cleanup.
            # Preserve the original initializer error and the actual secondary
            # object; no second cleanup or execution permission is attempted.
            BaseException.__getattribute__(failure, '__dict__')[
                'full_backend_cleanup_secondary_failure'] = secondary
        raise


def describe():
    return dict(schema=SCHEMA,
        status='EXACT_SOURCE_FULL_BACKEND_PREPARED_REAL_ISSUER_PENDING',
        source_bound_initializer_connected=True,
        owned_cleanup_implemented=True,
        independent_resource_reader_implemented=True,
        actual_monitor_factory_connected=False,
        real_execution_connected=False, execution_ready=False,
        actual_authority=False, gpu_capability_issued=False,
        real_reference_admitted=False, model_calls=0, optimizer_updates=0,
        cuda_reclamation_verified=False, scientific_completion=False,
        default_numpy_import=False, default_torch_import=False,
        raw_source_capture_is_authority=False,
        new_entry_consumed=False, lifetime_renewed=False,
        future_capability_validation_contract='IDEMPOTENT_LIVE_TOKEN_CHECK_RETURNS_ORIGINAL_PERMISSION_AFTER_ENTRY_CONSUMPTION')


def main(argv=None):
    if list(sys.argv[1:] if argv is None else argv) not in ([], ['--describe']):
        return 2
    print(json.dumps(describe(), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
