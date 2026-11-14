"""Default-closed C7 training wiring; no launcher or evaluation admission.

Only three source slots differ from frozen A/B functions: the option term
list, the loss selector callable, and the named LMDB-reset arm. Numerical
restore/train bodies, mapping lifetime and publication remain inherited.
No original module/registry is patched. All execution entry points are closed.
"""
import ast
import copy
from functools import lru_cache
import hashlib
from pathlib import Path

from assets.c010_owned_backend_v6 import OwnedBackend as PreviousBackend
from assets import c010_lmdb_mapping_arm_reset_v1 as M
from utils import c010_auxiliary_bundle_real_backend_v1 as B
from utils import c010_auxiliary_group_c7_v1 as C7

ROOT=Path(__file__).resolve().parents[1]
ARM='C7_group'
SOURCE_PINS={
    'utils/c010_auxiliary_bundle_prepare_v1.py':'f2c75adbb69e78359b72da035e6bdbb4d02828132ae12b39a110ce73d266a1a3',
    'utils/c010_auxiliary_bundle_real_backend_v1.py':'1acf2fa0c871385bbdfa81c04c4309fbd6cbd11ea800ce396f6954bd1db5d788',
    'assets/c010_lmdb_mapping_arm_reset_v1.py':'57a40c82a48613fb9205beed0c6f5e4074a34f4d291e5ce4d8035a018cdd3a16',
    'assets/c010_lmdb_mapping_cycle_v1.py':'d8c5505eac0a3be2af6c5cd357c322a00e544078d1b5465a58f92483959a3df2',
    'assets/c010_owned_backend_v5.py':'24e172a7245cf8aa595fd53d86a29cf16a989080e61da10f5a187aa572a8f405',
    'assets/c010_owned_backend_v6.py':'dbc78db237b7af0f026dbf0a5a799c14b6ebc0ae5850aea97f877de0258d884e',
    'utils/c010_auxiliary_group_c7_v1.py':'f7a1dc68e815bd9634dbb740b4076573ab99aefed5d8910499016093ded2e3aa',
}
REFERENCE_RESTORE_ANCHOR={
    'model':'47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5',
    'parent_adam':'a085aef7d5964e55a63adbe70a016fe99796b411f457c75fb373b8abb4231799',
    'trainable_layout':'c1ce9c1f09eb0dda79eb21f1ea1688b5ddda8ed45a1edcfc673eb5502688afb5',
    'rng_after_restore':'b249bd221a570bd94e4db020a0ff992ef4e4f73d1fbf98ff4fd25274e4c824b1',
}


def _arm(arm):
    B.require(arm==ARM,'Only the explicitly named C7 group is supported')


def _select_c7(terms,total,arm):
    _arm(arm)
    return C7.select_backward_scalar(terms,total)


def _source(path):
    raw=(ROOT/path).read_bytes()
    B.require(hashlib.sha256(raw).hexdigest()==SOURCE_PINS[path],
              'Frozen C7 reuse source changed: '+path)
    return ast.parse(raw.decode('utf-8'),filename=path)


class _Slot(ast.NodeTransformer):
    """Mask or replace exactly one named source slot, never a numerical body."""
    def __init__(self,kind,mask=False):
        self.kind,self.mask,self.count=kind,mask,0

    def visit_Assign(self,node):
        if self.kind=='options' and len(node.targets)==1 and ast.unparse(node.targets[0])=="cfg['c010_backward_terms']":
            self.count+=1
            B.require(ast.unparse(node.value)=="list(C.SELECTED_TERMS if arm == 'B_four' else C.ORIGINAL_TERMS)"
                      or self.mask,'Exact original option slot required')
            node.value=ast.Constant('C7_SLOT') if self.mask else ast.parse('list(C7.C7_TERMS)',mode='eval').body
            return node
        return self.generic_visit(node)

    def visit_Call(self,node):
        if self.kind=='restore' and ast.unparse(node.func) in ('C.select_backward_scalar','_select_c7'):
            self.count+=1
            B.require([ast.unparse(a) for a in node.args]==['instance.loss_terms','original_total','arm']
                      and not node.keywords,'Unchanged loss selector arguments')
            node.func=ast.Name(id='C7_SLOT' if self.mask else '_select_c7',ctx=ast.Load())
            return node
        return self.generic_visit(node)

    def visit_Compare(self,node):
        if self.kind=='mapping' and isinstance(node.left,ast.Name) and node.left.id=='arm':
            self.count+=1
            B.require(len(node.ops)==len(node.comparators)==1 and isinstance(node.ops[0],ast.NotIn),
                      'Exact mapping arm membership guard')
            B.require(self.mask or ast.literal_eval(node.comparators[0])==('A_nine','B_four'),
                      'Exact original mapping names')
            node.comparators[0]=ast.Constant('C7_SLOT') if self.mask else ast.parse("('C7_group',)",mode='eval').body
            return node
        return self.generic_visit(node)


@lru_cache(maxsize=1)
def derived_methods():
    """Compile declarations only; none of the returned method bodies are called."""
    for path in SOURCE_PINS:
        _source(path)
    base=_source('utils/c010_auxiliary_bundle_real_backend_v1.py')
    cls=next(n for n in base.body if isinstance(n,ast.ClassDef) and n.name=='RealBackend')
    mapping=_source('assets/c010_lmdb_mapping_arm_reset_v1.py')
    definitions={
        'options':next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_options'),
        'restore':next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_restore_parent'),
        'mapping':next(n for n in mapping.body if isinstance(n,ast.FunctionDef) and n.name=='reset_training_mapping_for_arm'),
    }
    methods,audit={},[]
    for kind,original in definitions.items():
        transform=_Slot(kind)
        changed=transform.visit(copy.deepcopy(original))
        B.require(transform.count==1,'Exactly one C7 source slot per function')
        before_mask,after_mask=_Slot(kind,True),_Slot(kind,True)
        before=before_mask.visit(copy.deepcopy(original));after=after_mask.visit(copy.deepcopy(changed))
        B.require(before_mask.count==after_mask.count==1 and
                  ast.dump(before,include_attributes=False)==ast.dump(after,include_attributes=False),
                  'Every unmodified AST node must be identical')
        namespace=dict(vars(M if kind=='mapping' else B),C7=C7,_select_c7=_select_c7)
        module=ast.fix_missing_locations(ast.Module(body=[changed],type_ignores=[]))
        exec(compile(module,'frozen_C7_'+kind,'exec'),namespace)
        methods[kind]=namespace[changed.name]
        audit.append(dict(function=original.name,changed_slots=1,all_other_nodes_identical=True,
            original_ast_sha256=hashlib.sha256(ast.dump(original,include_attributes=False).encode()).hexdigest(),
            derived_ast_sha256=hashlib.sha256(ast.dump(changed,include_attributes=False).encode()).hexdigest()))
    return methods,tuple(audit)


class C7TrainingBackend(PreviousBackend):
    @staticmethod
    def _closed(*args,**kwargs):
        raise RuntimeError('C7_TRAINING_DISABLED_NO_NEW_OWNER_OR_ACTIVATION')

    @staticmethod
    def _evaluation_closed(*args,**kwargs):
        raise RuntimeError('C7_EVALUATION_NOT_WIRED_DO_NOT_REUSE_AB_TRACKS')

    _admission=_closed
    run=_closed
    run_owned=_closed
    _generate=_evaluation_closed
    _scoring_bundles=_evaluation_closed
    _score_cpu=_evaluation_closed

    def describe(self):
        return dict(status='C7_TRAINING_SOURCE_WIRING_ONLY_NOT_RUN',arm=ARM,
            backward_terms=list(C7.C7_TERMS),original_nine_terms_still_logged=True,
            execution_enabled=False,training_authorized=False,execution_ready=False,
            real_state_verified=False,real_loss_graph_verified=False,
            single_C7_owner_implemented=False,evaluation_wiring_complete=False,
            quality_admission='NOT_EVALUATED',automatic_retry=False,queue=[])

    def _options(self,arm):
        B.require(arm in (ARM,'train_cache'),'Only C7 model or original training-cache setup role')
        methods,_=derived_methods()
        return methods['options'](self,arm)

    def _prepare_training_mapping(self,arm):
        _arm(arm)
        B.require(self.dataset is not None,'Original bounded training dataset required')
        methods,_=derived_methods()
        return methods['mapping'](self.dataset,arm)

    def _restore_parent(self,arm):
        _arm(arm)
        self._admission(None)  # Always closed in this source version, before model/data work.
        self._prepare_training_mapping(arm)
        methods,_=derived_methods()
        receipt=methods['restore'](self,arm)
        B.require(all(receipt[k]==v for k,v in REFERENCE_RESTORE_ANCHOR.items()),
                  'Actual C7 restoration must match the saved A/B anchor before updates')
        return receipt

    def _train_arm(self,arm,orders):
        _arm(arm)
        self._admission(None)  # No historical spec or permit enables this path.
        # Same fixed755-update,1505-field-call loop; no paired A/B run loop.
        return super()._train_arm(arm,orders)
