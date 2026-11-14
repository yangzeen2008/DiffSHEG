"""Same original CPU dispatch, with the two current owner evidence paths."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets.c010_antithetic_full_pair_once_lan_v3 import PairEvaluationContext
from assets.c010_antithetic_full_evaluation_scope_v1 import clone
from assets.c010_antithetic_full_evaluation_cpu_entry_v1 import child_main

if __name__=='__main__':clone(child_main,EvaluationContext=PairEvaluationContext)()
