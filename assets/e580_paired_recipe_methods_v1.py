"""Exact production trainer method closure; importing this file loads no framework."""
import ast
from pathlib import Path
from importlib.machinery import ModuleSpec
import sys, types

ROOT = Path(__file__).resolve().parents[1]
TRAINER = 'trainers/ddpm_beat_trainer.py'
ENTRY = {'forward', 'backward_G', 'update', 'zero_grad', 'clip_norm', 'step', '_maybe_profile_gradients'}


def method_unit():
    tree = ast.parse((ROOT / TRAINER).read_text('utf8'), filename=TRAINER)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DDPMTrainer_beat')
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    selected = set(ENTRY)
    while True:
        before = set(selected)
        for name in before:
            for node in ast.walk(methods[name]):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == 'self' and node.func.attr in methods:
                        selected.add(node.func.attr)
        if selected == before:
            break
    if selected & {'__init__', 'train', 'resume', 'generate', 'generate_batch'}:
        raise RuntimeError('Unexpected unrestricted trainer lifecycle in exact closure')
    body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in selected]
    unit = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name='ExactProductionTrainer', bases=[],
        keywords=[], body=body, decorator_list=[])], type_ignores=[]))
    compile(unit, TRAINER, 'exec')
    return unit, sorted(selected)


def route_dataset_leaves():
    if 'datasets' in sys.modules:
        raise RuntimeError('Dataset package must be fresh')
    package = types.ModuleType('datasets')
    package.__path__ = [str(ROOT / 'datasets')]
    package.__spec__ = ModuleSpec('datasets', loader=None, is_package=True)
    sys.modules['datasets'] = package


def load_real_trainer():
    # Deliberately lazy: the CPU preparation path never calls this function.
    import torch, numpy as np, math, os, json
    from collections import OrderedDict
    import datasets.rotation_converter as rot_cvt
    import utils.prefix_conditioning as prefix
    import utils.temporal_training as temporal
    import utils.training_safety as safety
    namespace = dict(torch=torch, np=np, math=math, os=os, json=json, OrderedDict=OrderedDict,
        F=torch.nn.functional, rot_cvt=rot_cvt, clip_grad_norm_=torch.nn.utils.clip_grad_norm_,
        dist=torch.distributed, pjoin=os.path.join)
    for module in (prefix, temporal, safety):
        namespace.update({name: getattr(module, name) for name in dir(module) if not name.startswith('__')})
    unit, names = method_unit()
    exec(compile(unit, TRAINER, 'exec'), namespace)
    return namespace['ExactProductionTrainer'], names
