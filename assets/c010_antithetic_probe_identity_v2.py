"""CPU-only fix preparation for repeated Windows ancestor enumeration.

The stopped v1 source, attempt and grant stay immutable. This module issues no
role, changes no deadline, imports no Torch and starts no worker. A future new
attempt must explicitly bind this provider instead of v1's per-open full walk.
"""
import copy
import os

from assets.c010_antithetic_learning_backend_v1 import require
from assets.c010_antithetic_probe_services_v1 import ProbeLease, actual_identity


def current_and_owner(owner):
    import psutil
    current = psutil.Process(os.getpid())
    parent = psutil.Process(owner['pid'])
    return dict(current=dict(pid=current.pid, create_time=current.create_time()),
                owner=dict(pid=parent.pid, create_time=parent.create_time()),
                owner_alive=parent.is_running())


class BoundIdentity:
    """Full ancestry at binding; creation identity and owner liveness every use.

    Creation lineage is established at registration/binding, rather than
    enumerated again for every open. Forked/reused identities fail the per-use
    comparison. The independent owner still observes all recorded identities.
    """
    def __init__(self, grant, *, full=actual_identity, fast=current_and_owner):
        self.owner, self.worker = copy.deepcopy(grant['owner']), copy.deepcopy(grant['worker'])
        first = full()
        require(first['current'] == self.worker and self.owner in first['ancestors'],
                'Full current worker/owner ancestry required at binding')
        self.full_observation, self.fast = copy.deepcopy(first), fast

    def __call__(self):
        current = self.fast(self.owner)
        require(current['current'] == self.worker and current['owner'] == self.owner
                and current['owner_alive'] is True, 'Creation identity or live owner changed')
        return copy.deepcopy(self.full_observation)


class ClosedIdentityV2Lease(ProbeLease):
    def activate(self, *args, **kwargs):
        raise RuntimeError('V2_IDENTITY_FIX_PREPARED_NO_NEW_ACTIVATION_OR_RETRY')

    def _bind_new_worker(self, *, full=actual_identity, fast=current_and_owner):
        require(not hasattr(self, '_identity_v2_bound'), 'Identity binding is single-use')
        self.identity = BoundIdentity(self.grant, full=full, fast=fast)
        self._identity_v2_bound = True
        return self.check('PUBLISH')
