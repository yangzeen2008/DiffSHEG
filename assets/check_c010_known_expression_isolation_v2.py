"""r2 of a source/tensor checker; correct import-vs-execution classification only."""
from pathlib import Path
import ast
import copy
import hashlib

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'assets/check_c010_known_expression_isolation_v1.py'


def main():
    source=ast.parse(SOURCE.read_text('utf8'))
    out_nodes=[n for n in source.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='OUT' for t in n.targets)]
    if len(out_nodes)!=1:raise RuntimeError('Expected one checker output directory')
    out_nodes[0].value=ast.parse("ROOT/'logs/c010_known_expression_isolation_20261024_r2'",mode='eval').body
    check_nodes=[n for n in ast.walk(source) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='check'
                 and n.args and isinstance(n.args[0],ast.Constant) and n.args[0].value=='no_model_or_training_modules_imported']
    if len(check_nodes)!=1:raise RuntimeError('Expected one overly broad module-import guard')
    node=check_nodes[0]
    expected=ast.parse("not any(name=='models' or name.startswith(('models.','trainers.','torch.optim')) for name in sys.modules)",mode='eval').body
    if ast.dump(node.args[1],include_attributes=False)!=ast.dump(expected,include_attributes=False):
        raise RuntimeError('Unexpected v1 guard; do not silently patch it')
    node.args[0]=ast.Constant('no_project_model_or_trainer_modules_imported')
    node.args[1]=ast.parse("not any(name=='models' or name=='trainers' or name.startswith(('models.','trainers.')) for name in sys.modules)",mode='eval').body
    function=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    path_index=next(i for i,n in enumerate(function.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='paths' for t in n.targets))
    function.body[path_index+1:path_index+1]=ast.parse("paths.append(ROOT/'assets/check_c010_known_expression_isolation_v1.py')").body
    source=ast.fix_missing_locations(source)
    namespace={'__name__':'__main__','__file__':str(Path(__file__).resolve())}
    exec(compile(source,str(SOURCE)+':import_guard_r2','exec'),namespace)


if __name__=='__main__':main()
