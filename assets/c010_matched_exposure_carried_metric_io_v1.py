"""Exact ten E9 byte imports, not a general worker metric-writing capability."""
import copy
import hashlib
from pathlib import Path

from assets.c010_matched_exposure_evaluation_scope_v1 import EvaluationIO as Parent
from assets.c010_antithetic_learning_backend_v1 import require
from utils import c010_auxiliary_bundle_prepare_v1 as C


class CarriedMetricIO(Parent):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        expected={'metrics/'+case['id']+'_E9.json' for case in C.cases()}
        supplied=self.manifest['carried_current_E9_metric_bindings']
        require(set(supplied)==expected,'Only the exact ten current E9 baseline packet imports')
        self.carried_metric_bindings=copy.deepcopy(supplied)
        for relative,binding in supplied.items():
            require(Path(binding['path']).name==Path(relative).name and not Path(binding['path']).resolve().is_relative_to(self.root)
                    and 0<binding['bytes']<=1<<20 and C.sha(binding['sha256']), 'Bound unchanged external E9 scalar packet')
            original=self.rules[relative]
            require(original==dict(kind='json',cap=1<<20,writers=['physical_scorer'],mode='create_once'),
                    'Original metric quota/mode/role seam only')
            self.rules[relative]=dict(original,writers=['worker'])
        self.rules['reused_generation_origin.json']=dict(kind='json',cap=1<<20,writers=['worker'],mode='create_once')

    def seal_file(self,path):
        p=Path(path).resolve();relative=self._relative(p)
        if relative in self.carried_metric_bindings:
            b=self.carried_metric_bindings[relative]
            require(self.role=='worker' and self.generation_unlocked, 'Current all30 gate before certified E9 scalar copy')
            require(p.stat().st_size==b['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==b['sha256'],
                    'Carried E9 output bytes must match the certified old metric; never fabricate or recompute')
        return super().seal_file(p)
