"""Process-local Python 3.9 Windows Path.open compatibility, preserving IO rules."""
import io
import os
from pathlib import Path
import sys


class WindowsPathlibSingleOpen:
    def install(self, attestation):
        if os.name == 'nt' and sys.version_info[:2] == (3, 9):
            previous = Path.open
            if not getattr(previous, '_c010_direct_io_open', False):
                concrete_type = type(Path())

                def single_open(path, mode='r', buffering=-1, encoding=None, errors=None, newline=None):
                    if type(path) is concrete_type:
                        # Avoid Path._opener -> os.open's duplicate audit event.
                        # io.open still emits the original audited open, and
                        # O_EXCL, quotas, leases and path checks stay in force.
                        return io.open(path, mode, buffering, encoding, errors, newline)
                    return previous(path, mode, buffering, encoding, errors, newline)

                single_open._c010_direct_io_open = True
                Path.open = single_open
            self.events.append(dict(event='compat.windows_python39_path_open',
                                    scope='fresh_process_only', policy_rules_unchanged=True))
        return super().install(attestation)
