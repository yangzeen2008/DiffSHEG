"""A narrow Windows os.devnull exception for the existing owned IO policy."""
import os


class WindowsNullDeviceOpen:
    def _audit(self, event, args):
        if (os.name == 'nt' and event == 'open' and len(args) == 3
                and isinstance(args[0], (str, bytes, os.PathLike))
                and os.fsdecode(args[0]).casefold() == os.devnull.casefold()):
            # subprocess._get_devnull uses os.open(os.devnull, os.O_RDWR).
            # Inspect this exact device spelling before filesystem resolution.
            mode, flags = args[1], args[2]
            allowed = os.O_RDWR | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOINHERIT', 0)
            if (mode is not None or not isinstance(flags, int)
                    or flags & ~allowed or flags & (os.O_WRONLY | os.O_RDWR) != os.O_RDWR):
                self._deny('Only the exact Windows null-device RDWR open is permitted')
            self.events.append(dict(event='open.windows_null_device',
                                    device=os.devnull, flags=flags, regular_file=False))
            if len(self.events) > 64:
                del self.events[:-64]
            return
        return super()._audit(event, args)
