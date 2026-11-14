"""Original physical scorer dispatch plus root-correct original JSON consumer."""
import ast
import copy
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_full_evaluation_cpu_entry_v1 as Original
from assets.c010_matched_exposure_evaluation_scope_v1 import EvaluationContext,decision_consumer


def body():
    tree=ast.parse(Path(Original.__file__).read_text('utf-8'))
    node=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='child_main'))
    branch=next(n for n in node.body if isinstance(n,ast.If) and ast.unparse(n.test)=="context.role == 'physical_scorer'")
    original_else=copy.deepcopy(branch.orelse)
    branch.orelse=ast.parse("R.checked(grant['backend_spec']['quality_consumer'])\ndecision_consumer(context)").body
    masked=copy.deepcopy(node)
    next(n for n in masked.body if isinstance(n,ast.If) and ast.unparse(n.test)=="context.role == 'physical_scorer'").orelse=original_else
    original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='child_main')
    Original.require(ast.dump(original)==ast.dump(masked),'Original CPU registration/physical scorer dispatch unchanged')
    ns=dict(vars(Original),EvaluationContext=EvaluationContext,decision_consumer=decision_consumer)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<matched-exposure-CPU-dispatch>', 'exec'),ns)
    return ns['child_main']


if __name__=='__main__':body()()
