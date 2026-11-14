"""Same bounded runtime namespace, with one zero-model metadata repair cap."""
import ast as _ast
from pathlib import Path as _Path

_original=_Path(__file__).resolve().parents[1]/'assets/run_c010_frozen_field_quality_v1.py'
_tree=_ast.parse(_original.read_text('utf8'))
_count=0;_body=[]
for _node in _tree.body:
    if isinstance(_node,_ast.ImportFrom) and _node.module=='utils':
        for _alias in _node.names:
            if _alias.name=='c010_frozen_field_quality_v1' and _alias.asname=='C':
                _alias.name='c010_frozen_field_quality_v2';_count+=1
    if isinstance(_node,_ast.If) and isinstance(_node.test,_ast.Compare) and isinstance(_node.test.left,_ast.Name) and _node.test.left.id=='__name__':
        continue
    _body.append(_node)
assert _count==1
exec(compile(_ast.fix_missing_locations(_ast.Module(body=_body,type_ignores=[])),
    '<unchanged_three_track_runtime_new_repair_namespace>','exec'),globals())
_original_make_token=make_token


def make_token(folder,plan):
    t=_original_make_token(folder,plan);origin=C.recovery_budget()
    for key in ('worker_deadline','watchdog_deadline','owner_deadline'):
        t[key]=min(t[key],origin[key])
    require(time.monotonic()<t['worker_deadline'],'Original remaining clock exhausted')
    t['original_budget_start']=origin['original_owner_start'];t['zero_model_preflight_repair_of']=origin['prior_attempt']
    return t


if __name__=='__main__':main()
