"""Process-local dependency cache routing and Python filesystem audit boundary.

No numerical/model imports or persistent configuration changes. An audit hook
is not an OS sandbox; direct native syscalls are outside this API's guarantee.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile


def child_environment(root, inherited=None):
    root=Path(root).resolve()
    env=dict(os.environ if inherited is None else inherited)
    paths=dict(TMPDIR=root/'temporary',TEMP=root/'temporary',TMP=root/'temporary',
               XDG_CACHE_HOME=root/'cache'/'xdg',TORCH_HOME=root/'cache'/'torch',
               NUMBA_CACHE_DIR=root/'cache'/'numba',MPLCONFIGDIR=root/'cache'/'matplotlib',
               WANDB_CACHE_DIR=root/'cache'/'wandb',WANDB_CONFIG_DIR=root/'cache'/'wandb_config',
               WANDB_DIR=root/'cache'/'wandb_run')
    env.update({k:str(v) for k,v in paths.items()})
    env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled')
    return env


class OwnedDependencyIO:
    def __init__(self, root, *, payload_allowlist=()):
        self.root=Path(root).resolve()
        self.allow={os.path.normcase(str(Path(p).resolve())) for p in payload_allowlist}
        self.payload_opens=[]
        self.events=[]
        self.cache_requests=[]
        self.installed=False

    def _path(self, value, dir_fd=None):
        if dir_fd not in (None,-1):
            raise RuntimeError('Owned IO does not permit directory-fd-relative mutation')
        if not isinstance(value,(str,bytes,os.PathLike)):
            raise RuntimeError('Owned IO mutation needs a concrete path')
        return Path(os.fsdecode(value)).resolve()

    def _mutation(self, event, paths):
        resolved=[self._path(path,fd) for path,fd in paths]
        allowed=all(p.is_relative_to(self.root) for p in resolved)
        self.events.append(dict(event=event,paths=[str(p) for p in resolved],allowed=allowed))
        if not allowed:
            raise RuntimeError('Owned IO denied '+event+': '+', '.join(str(p) for p in resolved))

    def audit(self, event, args):
        if event.startswith(('socket.connect','socket.getaddrinfo','urllib.Request')):
            raise RuntimeError('Dependency bootstrap network access forbidden')
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            p=self._path(args[0]);mode,flags=args[1],args[2]
            writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
            if writing:self._mutation('open.write',[(p,None)])
            if 'sealed' in str(p).lower():raise RuntimeError('Sealed source access forbidden')
            if p.suffix.lower() in ('.npy','.npz','.tar','.pt','.pth','.ckpt','.mdb','.bvh','.rng'):
                if os.path.normcase(str(p)) not in self.allow or writing:
                    raise RuntimeError('Unselected/read-only research payload: '+str(p))
                self.payload_opens.append(str(p))
        elif event=='os.mkdir':
            self._mutation(event,[(args[0],args[2])])
        elif event in ('os.remove','os.rmdir'):
            self._mutation(event,[(args[0],args[1])])
        elif event=='os.rename':
            self._mutation(event,[(args[0],args[2]),(args[1],args[3])])
        elif event in ('os.chmod','os.chown','os.symlink','os.link'):
            self.events.append(dict(event=event,paths=[str(args[0])],allowed=False))
            raise RuntimeError('Dependency bootstrap does not change permissions or create links')
        elif event=='os.truncate':
            self._mutation(event,[(args[0],None)])
        elif event=='os.utime':
            # Signature: path, times, ns, dir_fd. Keep metadata writes owned too.
            self._mutation(event,[(args[0],args[3])])

    def _cache(self, appname=None,appauthor=None,version=None,opinion=True,ensure_exists=False):
        description=dict(appname=appname,appauthor=appauthor,version=version,opinion=opinion)
        digest=hashlib.sha256(json.dumps(description,sort_keys=True).encode()).hexdigest()[:16]
        label=re.sub('[^A-Za-z0-9_.-]','_',str(appname or 'unnamed'))[:60]
        path=self.root/'cache'/'platformdirs'/(label+'_'+digest)
        self.cache_requests.append(dict(request=description,resolved=str(path)))
        if ensure_exists:path.mkdir(parents=True,exist_ok=True)
        return str(path)

    def install(self):
        if self.installed:raise RuntimeError('One bootstrap policy per child')
        if not self.root.is_dir():raise RuntimeError('Owned root must exist before installing policy')
        self.installed=True
        sys.addaudithook(self.audit)
        routed=child_environment(self.root)
        keys=('TMPDIR','TEMP','TMP','XDG_CACHE_HOME','TORCH_HOME','NUMBA_CACHE_DIR','MPLCONFIGDIR',
              'WANDB_CACHE_DIR','WANDB_CONFIG_DIR','WANDB_DIR')
        for key in keys:
            path=Path(routed[key]).resolve()
            if not path.is_relative_to(self.root):raise RuntimeError('Cache path escapes owned root')
            path.mkdir(parents=True,exist_ok=True)
        os.environ.update({key:routed[key] for key in keys})
        os.environ.update({key:routed[key] for key in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','WANDB_MODE')})
        tempfile.tempdir=routed['TMPDIR']
        import platformdirs
        context=self
        platformdirs.user_cache_dir=self._cache
        def cache_property(instance):
            return context._cache(instance.appname,instance.appauthor,instance.version,
                                  instance.opinion,instance.ensure_exists)
        platformdirs.PlatformDirs.user_cache_dir=property(cache_property)

    def snapshot(self):
        return dict(root=str(self.root),installed=self.installed,cache_requests=list(self.cache_requests),
                    filesystem_events=list(self.events),payload_files_opened=sorted(set(self.payload_opens)),
                    policy='Python audit checks only, not an OS sandbox')
