"""Production resource scanning during atomic JSON publication.

The prior scanner stays frozen. Only an exact bounded_json temp name that has
disappeared AND has a regular published counterpart may be accounted via that
counterpart. Other missing paths, reparse aliases and access errors stop.
Sizes are a conservative live-scan estimate, never an atomic tree snapshot.
"""
import os
from pathlib import Path
import re

from utils.c010_es_owned_process import ResourceGuard,Identity,require

PARTIAL=re.compile(r'^(.*\.json)\.partial_[0-9a-f]{16}$')


def checked_stat(path,root):
    s=path.lstat()
    require(not (getattr(s,'st_file_attributes',0)&0x400) and not path.is_symlink(),'Reparse point in production outputs')
    require(path.resolve().is_relative_to(root),'Production output escaped owned root')
    return s


def live_output_sizes(folder,*,walk=os.walk):
    original=Path(folder);root=original.resolve(strict=True);checked_stat(original,root)
    total=logs=0
    def fail(exc):raise exc
    for base,dirs,files in walk(root,followlinks=False,onerror=fail):
        for name in dirs+files:
            path=Path(base)/name
            try:s=checked_stat(path,root)
            except FileNotFoundError:
                match=PARTIAL.fullmatch(name)
                require(name in files and match is not None,'Missing non-publication output during scan')
                path=Path(base)/match.group(1)
                s=checked_stat(path,root)
                require(path.is_file(),'Published JSON counterpart must be a regular file')
            if name in files:
                total+=s.st_size
                if path.suffix in ('.txt','.jsonl'):logs+=s.st_size
    return total,logs


class LiveResourceGuard(ResourceGuard):
    """Same owner/Job/RSS checks, new bounded publication-aware tree scan."""
    def sample(self,deadline_kind='worker_deadline'):
        import psutil
        require(Identity(**self.token['owner']).alive(),'Original production owner no longer alive')
        require(self.clock()<self.token[deadline_kind],'Absolute production deadline')
        root=Path(self.token['output_dir']);require(not (root/'STOP').exists(),'Production stop marker')
        members=self.job.members();rss=0
        for pid in members:
            try:
                identity=Identity.observe(pid);self.known[(pid,identity.created)]=identity
                rss+=psutil.Process(pid).memory_info().rss
            except psutil.NoSuchProcess:continue
            except OSError:require(pid not in self.job.members(),'Cannot inspect a live owned production process')
        self.peak_RSS=max(self.peak_RSS,rss)
        require(rss<=self.token['limits']['worker_RSS_bytes'],'Production whole Job RSS cap')
        total,logs=live_output_sizes(root)
        require(total<=self.token['limits']['output_bytes'] and logs<=self.token['limits']['log_bytes'],'Production output/log caps')
        return dict(pids=sorted(members),RSS_bytes=rss,output_bytes=total,log_bytes=logs)
