"""Validate both Python-level and pathlib low-level read-only audit events."""
from pathlib import Path
import os

def read_event_is_readonly(path,mode,flags,allowed):
    if Path(os.fsdecode(path)).resolve() not in allowed:return False
    if not isinstance(flags,int) or flags<0:return False
    forbidden=os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND|os.O_EXCL
    if flags&forbidden:return False
    # pathlib can emit a second event with mode=None via its os.open opener.
    # The OS access flags are authoritative for that event; O_RDONLY is zero.
    return mode is None or (isinstance(mode,str) and mode.startswith('r') and not any(v in mode for v in 'wa+'))
