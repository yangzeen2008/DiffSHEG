"""Dormant metadata publication correction; v5 and consumed actors stay intact.

No launcher or admission change. Numerical methods remain inherited unchanged.
The owned root has already been created by the owner before IO installation.
"""
import json

from assets.c010_owned_backend_v5 import OwnedBackend as PreviousOwnedBackend
from assets.c010_owned_runtime_control_v5 import require


class OwnedBackend(PreviousOwnedBackend):
    def _save_json(self, relative, value):
        path = self.out/relative
        require(path.resolve().is_relative_to(self.out), 'Owned JSON boundary')
        # Even mkdir(exist_ok=True) emits os.mkdir on an existing root. Avoid
        # that redundant operation; retain the original audit policy unchanged.
        if path.parent != self.out:
            path.parent.mkdir(parents=True, exist_ok=True)
        with self.context.io.open_bounded(path, 'x') as stream:
            stream.write(json.dumps(value, indent=2, allow_nan=False))
