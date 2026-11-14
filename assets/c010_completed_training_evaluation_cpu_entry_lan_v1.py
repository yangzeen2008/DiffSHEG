"""Same original 30 scorers/one JSON consumer; no model or training child."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets.c010_completed_training_evaluation_scope_v1 import EvaluationContext
from assets.c010_antithetic_full_evaluation_scope_v1 import clone
from assets.c010_antithetic_full_evaluation_cpu_entry_v1 import child_main

if __name__=='__main__':clone(child_main,EvaluationContext=EvaluationContext)()
