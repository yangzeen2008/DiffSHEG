"""Only new repeat-loader fault checks. No tensors, parents, labels or training."""
import argparse
import ast
import copy
from contextlib import contextmanager
from importlib.machinery import ModuleSpec
from pathlib import Path
import subprocess
import sys
import time
import types
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding,python_command
from utils.c010_owned_dataset_route_v1 import OwnedDatasetRoute
from utils import c010_repeat_parent_loader_v1 as loader
from utils import c010_split_learning_contract_v1 as L
from utils import c010_split_quality_contract_v1 as Q


def main():
    start=time.monotonic();out=ROOT/'logs/c010_repeat_loader_repair_20261025';out.mkdir(exist_ok=False)
    require(not any(n=='datasets' or n.startswith('datasets.') for n in sys.modules),'Fresh standalone fixture process')
    results=[];number=[0]
    def reject(fn):
        try:fn()
        except (RuntimeError,ValueError):return
        raise AssertionError('Expected owned-route rejection')
    def passed(name):
        require(time.monotonic()-start<90,'Bounded new route tests');results.append(dict(name=name,passed=True))
    @contextmanager
    def isolated():
        require(not any(n=='datasets' or n.startswith('datasets.') for n in sys.modules),'No real packages in fixture process')
        try:yield
        finally:
            for name in list(sys.modules):
                if name=='datasets' or name.startswith('datasets.'):del sys.modules[name]
    def fixture():
        number[0]+=1;folder=out/f'fixture_{number[0]}';folder.mkdir();leaf=folder/'rotation_converter.py';leaf.write_text('VALUE = 7\n','utf-8')
        def factory():
            p=types.ModuleType('datasets');p.__path__=[str(folder)];p.__spec__=ModuleSpec('datasets',loader=None,is_package=True);sys.modules['datasets']=p
        return OwnedDatasetRoute(fixture_root=folder,fixture_factory=factory),leaf
    def add_leaf(path,name='rotation_converter'):
        m=types.ModuleType('datasets.'+name);m.__file__=str(path);m.__spec__=ModuleSpec(m.__name__,loader=None,origin=str(path));sys.modules[m.__name__]=m
        setattr(sys.modules['datasets'],name,m);return m
    def sealed():
        owner,leaf=fixture()
        with owner.loading():owner.route();add_leaf(leaf);owner.seal()
        return owner,leaf

    with isolated():
        from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves
        route_dataset_leaves();reject(route_dataset_leaves)
    passed('original_second_route_reproduces_exact_freshness_fault_without_model')
    with isolated():
        owner,leaf=fixture();calls=[]
        def fake_pair(plan,*,check_budget):
            check_budget();owner.route()
            if owner.leaves is None:add_leaf(leaf)
            result=types.SimpleNamespace(reference=object(),candidate=object());calls.append(result);owner.seal();return result
        with patch.object(loader,'_ROUTE',owner),patch.object(loader,'_load_pair',fake_pair):
            u=loader.load_original_parents({},check_budget=lambda:None);w=loader.load_original_parents({},check_budget=lambda:None)
        require(len(calls)==2 and u.reference is not w.reference and u.candidate is not w.candidate and not owner.poisoned,'Repeat route; distinct modeled parent objects')
    passed('repaired_public_wrapper_supports_two_loads_and_distinct_modeled_parent_objects')
    with isolated():
        owner,_=fixture();foreign=types.ModuleType('datasets');sys.modules['datasets']=foreign
        def bad():
            with owner.loading():owner.route()
        reject(bad);require(sys.modules['datasets'] is foreign and owner.poisoned,'Foreign package not adopted or replaced')
    passed('foreign_package_rejected_without_deleting_or_adopting_it')
    for change in ('object','path','spec'):
        with isolated():
            owner,_=sealed()
            if change=='object':sys.modules['datasets']=types.ModuleType('datasets')
            elif change=='path':owner.package.__path__=['elsewhere']
            else:owner.package.__spec__=ModuleSpec('datasets',loader=None,is_package=True)
            reject(owner.route)
    passed('owned_package_object_path_and_spec_changes_rejected')
    for change in ('leaf_object','leaf_bytes','extra_leaf'):
        with isolated():
            owner,leaf=sealed()
            if change=='leaf_object':add_leaf(leaf)
            elif change=='leaf_bytes':leaf.write_text('VALUE = 8\n','utf-8')
            else:add_leaf(leaf,'unexpected')
            reject(owner.route)
    passed('sealed_leaf_object_source_bytes_and_import_set_changes_rejected')
    with isolated():
        owner,_=fixture()
        def failing():
            with owner.loading():owner.route();raise ValueError('modeled loader fault')
        reject(failing);require(owner.poisoned,'Failed loader owner poisoned');reject(owner.route)
        fresh,_=fixture()
        with fresh.loading():
            def nested():
                with fresh.loading():pass
            reject(nested)
    passed('failed_and_reentrant_loader_scopes_cannot_be_reused')

    def function(file,name,cls=None):
        tree=ast.parse((ROOT/file).read_text('utf-8'));nodes=tree.body if cls is None else next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls).body
        return copy.deepcopy(next(n for n in nodes if isinstance(n,ast.FunctionDef) and n.name==name))
    old=function('utils/c010_es_bound_inputs.py','load_original_parents');new=function('utils/c010_repeat_parent_loader_v1.py','_load_pair');old.name=new.name
    old.body=[n for n in old.body if not (isinstance(n,ast.ImportFrom) and n.module=='assets.e580_paired_recipe_methods_v1')
        and not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='route_dataset_leaves')]
    new.body=[n for n in new.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Attribute)
        and isinstance(n.value.func.value,ast.Name) and n.value.func.value.id=='_ROUTE' and n.value.func.attr in ('route','seal'))]
    require(ast.dump(old)==ast.dump(new),'All original parent/checkpoint/config/model/state checks preserved')
    def same(oldfile,newfile,name,oldclass=None,newclass=None):
        a=function(oldfile,name,oldclass);b=function(newfile,name,newclass)
        aliases={'utils.c010_repeat_parent_loader_v1':'utils.c010_es_bound_inputs','utils.c010_split_learning_ports_v2':'utils.c010_split_learning_ports_v1','utils.c010_split_quality_capture_v2':'utils.c010_split_quality_capture_v1'}
        for node in ast.walk(b):
            if isinstance(node,ast.ImportFrom):node.module=aliases.get(node.module,node.module)
        require(ast.dump(a)==ast.dump(b),'Only declared repair import differs: '+name)
    same('utils/c010_split_learning_ports_v1.py','utils/c010_split_learning_ports_v2.py','initialize','RealPorts','RealPorts')
    same('utils/c010_split_quality_capture_v1.py','utils/c010_split_quality_capture_v2.py','restore_real_endpoint')
    for name in ('worker','scorer','stage','run'):same('assets/run_c010_split_learning_v1.py','assets/run_c010_split_learning_v2.py',name)
    for name in ('generate','score','stage','run'):same('assets/run_c010_split_quality_v1.py','assets/run_c010_split_quality_v2.py',name)
    passed('AST_confirms_original_loader_checks_controller_resources_updates_capture_and_scoring_unchanged')
    learning=ROOT/'logs/c010_split_learning_runtime_v2_20261025/disabled_protocol_v2.json';quality=ROOT/'logs/c010_split_quality_runtime_v2_20261025/disabled_template_v2.json'
    for script,protocol,reason,read,source in (
        ('assets/run_c010_split_learning_v2.py',learning,'Learning disabled before scope/token/data/model/optimizer',L.load,L.sources),
        ('assets/run_c010_split_quality_v2.py',quality,'Quality disabled before token/output/model/labels',Q.load,Q.sources)):
        p=read(protocol);source(p);denied=out/(Path(script).stem+'_must_not_exist')
        result=subprocess.run(python_command(ROOT/script,['--run','--out',str(denied)],venv_root=ROOT/'.venv'),cwd=ROOT,capture_output=True,text=True,timeout=20,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        # Learning CLI rejects flags before the deeper admit message.
        expected='Learning disabled before token/output/data/model/optimizer' if 'learning' in script else reason
        require(result.returncode!=0 and expected in result.stderr and not denied.exists(),'Actual new disabled CLI stays off')
    passed('both_new_public_CLIs_reject_before_attempt_model_or_label_creation')
    require('torch' not in sys.modules and not any(n.split('.')[0] in ('models','trainers') for n in sys.modules),'No tensor/model/trainer imports')
    files=('utils/c010_owned_dataset_route_v1.py','utils/c010_repeat_parent_loader_v1.py','utils/c010_split_learning_ports_v2.py','utils/c010_split_quality_capture_v2.py','assets/run_c010_split_learning_v2.py','assets/run_c010_split_quality_v2.py','assets/verify_c010_owned_dataset_route_v1.py')
    report=dict(schema='c010_repeat_loader_offline_repair_v1',status='OWNED_REPEAT_LOADER_OFFLINE_PASS_REAL_GPU_UNVALIDATED',passed=len(results),tests=results,
        actual_neural_forwards=0,actual_AD=0,actual_optimizer_instances=0,actual_updates=0,actual_sampling=0,actual_label_payload_reads=0,
        modeled_parent_objects_not_real_parent_loads=True,old_test_suites_rerun=False,old_source_files_unchanged=True,
        real_GPU_repair_validated=False,execution_enabled=False,new_start_scope_created=False,
        elapsed_seconds=time.monotonic()-start,source_bindings=[file_binding(ROOT/f) for f in files],protocol_bindings=[file_binding(learning),file_binding(quality)],queued_actions=[])
    bounded_json(out/'offline_repair_result_v1.json',report);print(dict(status=report['status'],passed=len(results),elapsed_seconds=report['elapsed_seconds']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true',required=True);parser.parse_args();main()
