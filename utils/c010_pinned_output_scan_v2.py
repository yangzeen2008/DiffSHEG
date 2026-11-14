"""Windows full census v2: preserve native filename casing in all filesystem calls.

No cached leaf size/attributes, incremental ledger, or relaxed output limits.
Directory handles deny deletion/renaming while traversed. Their canonical paths
are checked before and after enumeration; all leaf metadata is read fresh.
Like the frozen scanner this is a conservative live census, not an atomic tree
snapshot. Only a vanished exact bounded_json partial can use a regular final.
"""
import ctypes
from ctypes import wintypes
from functools import lru_cache
import os
from pathlib import Path
import stat

from utils.c010_es_owned_process import require
from utils.c010_ce_live_outputs import PARTIAL,LiveResourceGuard
from utils.c010_completed_sample_guard_v1 import CompletedSampleGuard


class FileInfo(ctypes.Structure):
    _fields_=[('attributes',wintypes.DWORD),('created',wintypes.FILETIME),('accessed',wintypes.FILETIME),('written',wintypes.FILETIME),
        ('volume',wintypes.DWORD),('size_hi',wintypes.DWORD),('size_lo',wintypes.DWORD),('links',wintypes.DWORD),('index_hi',wintypes.DWORD),('index_lo',wintypes.DWORD)]


@lru_cache(maxsize=1)
def api():
    require(os.name=='nt','Pinned output scanner is Windows-only')
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE];k.CreateFileW.restype=wintypes.HANDLE
    k.GetFileInformationByHandle.argtypes=[wintypes.HANDLE,ctypes.POINTER(FileInfo)];k.GetFileInformationByHandle.restype=wintypes.BOOL
    k.GetFinalPathNameByHandleW.argtypes=[wintypes.HANDLE,wintypes.LPWSTR,wintypes.DWORD,wintypes.DWORD];k.GetFinalPathNameByHandleW.restype=wintypes.DWORD
    k.CloseHandle.argtypes=[wintypes.HANDLE];k.CloseHandle.restype=wintypes.BOOL
    return k


def canonical(handle):
    k=api();size=512
    while size<=32768:
        buf=ctypes.create_unicode_buffer(size);n=k.GetFinalPathNameByHandleW(handle,buf,size,0)
        if not n:raise ctypes.WinError(ctypes.get_last_error())
        if n<size:
            path=buf.value
            if path.startswith('\\\\?\\UNC\\'):path='\\\\'+path[8:]
            elif path.startswith('\\\\?\\'):path=path[4:]
            return os.path.normpath(path)
        size=n+1
    raise ValueError('Canonical directory path exceeded Windows limit')


class DirectoryPin:
    def __init__(self,path,*,root=None,expected=None):
        self.path=os.path.abspath(os.fspath(path));self.root=root;self.expected=expected;self.handle=None;self.canonical=None

    def __enter__(self):
        k=api()
        # LIST_DIRECTORY|READ_ATTRIBUTES; attributes-only handles do not provide
        # the tested rename exclusion. SHARE_READ|WRITE excludes DELETE.
        self.handle=k.CreateFileW(self.path,0x81,0x3,None,3,0x02000000|0x00200000,None)
        if self.handle in (None,ctypes.c_void_p(-1).value):self.handle=None;raise ctypes.WinError(ctypes.get_last_error())
        try:
            info=FileInfo()
            if not k.GetFileInformationByHandle(self.handle,ctypes.byref(info)):raise ctypes.WinError(ctypes.get_last_error())
            require(info.attributes&0x10 and not info.attributes&0x400,'Output directory must be a non-reparse directory')
            self.canonical=canonical(self.handle)
            if self.root is not None:require(os.path.commonpath((os.path.normcase(self.root),os.path.normcase(self.canonical)))==os.path.normcase(self.root),'Pinned directory escaped owned root')
            if self.expected is not None:require(os.path.normcase(self.canonical)==os.path.normcase(os.path.normpath(self.expected)),'Directory lookup changed during traversal')
            return self
        except BaseException:
            k.CloseHandle(self.handle);self.handle=None;raise

    def __exit__(self,kind,value,tb):
        try:
            if kind is None:
                info=FileInfo()
                if not api().GetFileInformationByHandle(self.handle,ctypes.byref(info)):raise ctypes.WinError(ctypes.get_last_error())
                require(info.attributes&0x10 and not info.attributes&0x400,'Pinned directory became a reparse point during census')
                require(canonical(self.handle)==self.canonical,'Pinned directory relocated during census')
        finally:
            api().CloseHandle(self.handle);self.handle=None


def checked_leaf(path):
    s=os.stat(path,follow_symlinks=False)
    require(not getattr(s,'st_file_attributes',0)&0x400 and not stat.S_ISLNK(s.st_mode),'Reparse point in production outputs')
    return s


def live_output_sizes(folder,*,scandir=os.scandir):
    total=logs=0
    with DirectoryPin(folder) as top:
        root=top.canonical
        def scan(directory,depth):
            nonlocal total,logs
            require(depth<=64,'Bounded output-directory recursion')
            with scandir(directory.canonical) as entries:
                for entry in entries:
                    name=entry.name
                    require(name not in ('','.','..') and '/' not in name and '\\' not in name,'Enumerator must return a single child name')
                    path=os.path.join(directory.canonical,name);was_dir=entry.is_dir(follow_symlinks=False)
                    try:s=checked_leaf(path)
                    except FileNotFoundError:
                        match=PARTIAL.fullmatch(name)
                        require(not was_dir and match is not None,'Missing non-publication output during scan')
                        path=os.path.join(directory.canonical,match.group(1));s=checked_leaf(path)
                        require(stat.S_ISREG(s.st_mode),'Published JSON counterpart must be a regular file')
                    is_dir=stat.S_ISDIR(s.st_mode)
                    require(is_dir==was_dir,'Output node type changed during enumeration')
                    if is_dir:
                        with DirectoryPin(path,root=root,expected=path) as child:scan(child,depth+1)
                    else:
                        total+=s.st_size
                        if os.path.splitext(name)[1] in ('.txt','.jsonl'):logs+=s.st_size
        scan(top,0)
    return total,logs


class FastLiveResourceGuard(LiveResourceGuard):
    def sample(self,deadline_kind='worker_deadline'):
        import psutil
        from utils.c010_es_owned_process import Identity
        require(Identity(**self.token['owner']).alive(),'Original production owner no longer alive')
        require(self.clock()<self.token[deadline_kind],'Absolute production deadline')
        root=Path(self.token['output_dir']);require(not (root/'STOP').exists(),'Production stop marker')
        members=self.job.members();rss=0
        for pid in members:
            try:
                identity=Identity.observe(pid);self.known[(pid,identity.created)]=identity;rss+=psutil.Process(pid).memory_info().rss
            except psutil.NoSuchProcess:continue
            except OSError:require(pid not in self.job.members(),'Cannot inspect a live owned production process')
        self.peak_RSS=max(self.peak_RSS,rss);require(rss<=self.token['limits']['worker_RSS_bytes'],'Production whole Job RSS cap')
        total,logs=live_output_sizes(root)
        require(total<=self.token['limits']['output_bytes'] and logs<=self.token['limits']['log_bytes'],'Production output/log caps')
        return dict(pids=sorted(members),RSS_bytes=rss,output_bytes=total,log_bytes=logs)


class FastCompletedSampleGuard(CompletedSampleGuard,FastLiveResourceGuard):
    """Reuse frozen completed-scan cadence; its super() selects the new census."""
    pass
