"""Process-owned repeat routing; no adoption or replacement of foreign packages."""
from contextlib import contextmanager
from pathlib import Path
import sys
import threading
import types
from utils.c010_es_owned_process import require,file_binding

ROOT=Path(__file__).resolve().parents[1]


class OwnedDatasetRoute:
    def __init__(self,*,fixture_root=None,fixture_factory=None):
        require((fixture_root is None)==(fixture_factory is None),'Explicit paired fixture dependencies')
        self.root=(ROOT/'datasets' if fixture_root is None else Path(fixture_root)).resolve()
        self.factory=fixture_factory
        self.package=None;self.spec=None;self.leaves=None;self.poisoned=False;self.lock=threading.Lock()

    def _header(self):
        p=self.package
        require(type(p) is types.ModuleType and sys.modules.get('datasets') is p,'Only this process-owned dataset package')
        require(p.__path__==[str(self.root)] and p.__spec__ is self.spec and self.spec.name=='datasets'
            and self.spec.loader is None and self.spec.origin is None and self.spec.submodule_search_locations==[]
            and getattr(p,'__file__',None) is None and getattr(p,'__loader__',None) is None,'Owned dataset route metadata unchanged')

    def _current_leaves(self):
        result={}
        for name,module in tuple(sys.modules.items()):
            if not name.startswith('datasets.'):continue
            require(type(module) is types.ModuleType and isinstance(getattr(module,'__file__',None),str),'Only explicit source dataset leaves')
            path=Path(module.__file__).resolve(strict=True)
            require(path.is_relative_to(self.root) and path.suffix=='.py','Dataset leaf source stays in owned folder')
            require(getattr(module,'__spec__',None) is not None and Path(module.__spec__.origin).resolve()==path,'Dataset leaf import source identity')
            parent,_,leaf=name.rpartition('.')
            require(sys.modules.get(parent) is not None and getattr(sys.modules[parent],leaf,None) is module,'Dataset package leaf reference unchanged')
            result[name]=(module,file_binding(path))
        return result

    def _same_leaves(self):
        current=self._current_leaves()
        require(set(current)==set(self.leaves) and all(current[k][0] is self.leaves[k][0] and current[k][1]==self.leaves[k][1]
            for k in current),'Exact sealed dataset leaf objects and bytes')

    def route(self):
        require(not self.poisoned,'Failed route owner cannot be retried')
        if self.package is None:
            require(not any(n=='datasets' or n.startswith('datasets.') for n in sys.modules),'First owned route must be fresh')
            if self.factory is None:
                from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
                route_dataset_leaves()
            else:self.factory()
            self.package=sys.modules['datasets'];self.spec=self.package.__spec__;self._header()
        else:
            require(self.leaves is not None,'Previous parent load must seal successfully')
            self._header();self._same_leaves()

    def seal(self):
        self._header()
        if self.leaves is None:self.leaves=self._current_leaves()
        else:self._same_leaves()

    @contextmanager
    def loading(self):
        require(not self.poisoned and self.lock.acquire(blocking=False),'Exclusive live parent loader owner')
        try:
            yield
        except BaseException:
            self.poisoned=True
            raise
        finally:self.lock.release()
