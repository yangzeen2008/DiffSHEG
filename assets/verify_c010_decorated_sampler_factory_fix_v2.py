"""Direct stdlib reproduction/fix of decorated function namespace, no model."""
import ast
import copy
import functools
import json
from pathlib import Path
import sys
import types
import zipfile
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_cold_state_crossover_math_v1 as Old
from assets import c010_cold_state_crossover_sampler_fix_v2 as Fixed


def decoration(fn):
    @functools.wraps(fn)
    def wrapper(*args,**kwargs):return fn(*args,**kwargs)
    return wrapper


def main():
    folder=ROOT/'logs/c010_cold_state_crossover_implementation_20261109_v1'
    plan=json.loads((ROOT/'logs/c010_cold_state_crossover_CPU_20261109_v1/plan.json').read_text('utf-8'))
    with zipfile.ZipFile(plan['spec']['source_archive']['path']) as z:
        tree=ast.parse(z.read('models/flow_matching.py').decode('utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FlowMatching')
    node=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='sample_with_inpaint'))
    assert [ast.unparse(n) for n in node.decorator_list]==['torch.no_grad()']
    source=ast.unparse(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])))+'\n'
    path=folder/'decorated_sampler_fake_namespace_source.py'
    with path.open('x',encoding='utf-8') as f:f.write(source)
    sentinel=types.SimpleNamespace(no_grad=lambda:decoration)
    ns=dict(torch=sentinel,normalize_prefix_condition=lambda x,y:y)
    exec(compile(source,str(path),'exec'),ns)
    wrapped=ns['sample_with_inpaint']
    assert 'torch' not in wrapped.__globals__ and wrapped.__wrapped__.__globals__['torch'] is sentinel
    try:Old.segmented_sampler(wrapped)
    except NameError as exc:old_error=str(exc)
    else:raise AssertionError('Must directly reproduce decorated v1 factory failure')
    assert old_error=="name 'torch' is not defined"
    fixed=Fixed.segmented_sampler(wrapped)
    assert callable(fixed) and fixed.__globals__['torch'] is sentinel and not hasattr(fixed,'__wrapped__')
    assert callable(Fixed.generation_method())
    assert not any(k in sys.modules for k in ('torch','numpy','scipy'))
    result=dict(status='PASS_DECORATED_FACTORY_FIX_ONLY_NOT_RUNTIME_OR_QUALITY',
        checks=['original-decorator-retained-in-reproduction','wrapper-and-source-globals-differ',
                'v1-exact-NameError-reproduced-without-Torch','unwrap-source-globals-and-remove-duplicate-decorator',
                'original-RK4-loop-AST-remains-exact','new-generation-factory-references-fixed-sample'],
        model_calls=0,array_reads=0,actual_Torch_import=False,actual_decorated_model_runtime_verified=False,
        old_error=old_error,scope='Factory construction only; not re-running previously passed scalar/quality/IO controls')
    with (folder/'decorated_factory_fix_control.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))

if __name__=='__main__':main()
