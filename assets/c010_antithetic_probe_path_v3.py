"""Independent bytes-path compatibility fix; no role issuer or neural imports.

Normalize concrete OS paths using the existing mutation resolver before the
unchanged probe read/write policy. Descriptor opens remain restricted by v1.
"""
import types

from assets.c010_antithetic_probe_services_v1 import ProbeIO, ProbeServices


class ProbeIOV3(ProbeIO):
    def authorize_open(self, path, mode='r', flags=0):
        return super().authorize_open(self._path(path), mode, flags)


class ClosedPathV3Services(ProbeServices):
    def initialize(self, *args, **kwargs):
        raise RuntimeError('V3_PATH_FIX_PREPARED_NO_ACTIVATION_OR_RETRY')

    _original = ProbeServices._initialize_owned
    _initialize_owned = types.FunctionType(
        _original.__code__, dict(_original.__globals__, ProbeIO=ProbeIOV3),
        _original.__name__, _original.__defaults__, _original.__closure__)

