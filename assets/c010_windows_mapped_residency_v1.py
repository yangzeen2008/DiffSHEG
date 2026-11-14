"""Read-only self-process mapped-file residency using documented Windows APIs."""
import ctypes as C
from ctypes import wintypes as W
import os


class BasicInfo(C.Structure):
    _fields_ = [('base', C.c_void_p), ('allocation', C.c_void_p),
                ('allocation_protect', W.DWORD), ('partition', W.WORD),
                ('size', C.c_size_t), ('state', W.DWORD),
                ('protect', W.DWORD), ('kind', W.DWORD)]


class WorkingSetEx(C.Structure):
    _fields_ = [('address', C.c_void_p), ('flags', C.c_size_t)]


class MappedResidency:
    def __init__(self):
        assert os.name == 'nt' and C.sizeof(C.c_void_p) == 8
        assert C.sizeof(BasicInfo) == 48 and BasicInfo.size.offset == 24
        assert C.sizeof(WorkingSetEx) == 16
        self.kernel = C.WinDLL('kernel32', use_last_error=True)
        self.psapi = C.WinDLL('psapi', use_last_error=True)
        self.kernel.GetCurrentProcess.restype = W.HANDLE
        self.process = self.kernel.GetCurrentProcess()
        self.kernel.VirtualQueryEx.argtypes = [W.HANDLE, C.c_void_p, C.POINTER(BasicInfo), C.c_size_t]
        self.kernel.VirtualQueryEx.restype = C.c_size_t
        self.psapi.GetMappedFileNameW.argtypes = [W.HANDLE, C.c_void_p, W.LPWSTR, W.DWORD]
        self.psapi.GetMappedFileNameW.restype = W.DWORD
        self.psapi.QueryWorkingSetEx.argtypes = [W.HANDLE, C.c_void_p, W.DWORD]
        self.psapi.QueryWorkingSetEx.restype = W.BOOL
        self.page = 4096

    def info(self, address):
        item = BasicInfo()
        if not self.kernel.VirtualQueryEx(self.process, address, C.byref(item), C.sizeof(item)):
            raise C.WinError(C.get_last_error())
        return item

    def mapped_name(self, address):
        text = C.create_unicode_buffer(32768)
        length = self.psapi.GetMappedFileNameW(self.process, address, text, len(text))
        return text.value if length else None

    def identify(self, address, expected_path):
        info = self.info(address)
        name = self.mapped_name(address)
        suffix = str(expected_path)[2:].replace('/', '\\').casefold()
        assert info.kind == 0x40000 and info.state == 0x1000 and name
        assert name.casefold().endswith(suffix), 'Buffer must belong to selected LMDB file'
        assert info.allocation and int(info.allocation) % self.page == 0
        return int(info.allocation), dict(mapped_file=name, region_size_bytes=int(info.size),
                                         region_type=int(info.kind), region_state=int(info.state))

    def resident(self, base, size):
        pages = (size+self.page-1)//self.page
        block = (WorkingSetEx * 65536)()
        valid = shareable = 0
        for offset in range(0, pages, len(block)):
            count = min(len(block), pages-offset)
            for i in range(count):
                block[i].address = base+(offset+i)*self.page
                block[i].flags = 0
            if not self.psapi.QueryWorkingSetEx(self.process, block, count*C.sizeof(WorkingSetEx)):
                raise C.WinError(C.get_last_error())
            for i in range(count):
                flags = block[i].flags
                if flags & 1:
                    valid += 1
                    shareable += bool(flags & (1 << 15))
        return dict(queried_file_pages=pages, resident_pages=valid,
                    mapped_resident_bytes=valid*self.page,
                    mapped_resident_shareable_bytes=shareable*self.page,
                    mapped_resident_nonshareable_bytes=(valid-shareable)*self.page)
