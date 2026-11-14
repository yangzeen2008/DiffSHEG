"""Original20 metric/JSON CPU bodies under the new scalar-only context."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets.c010_matched_exposure_cpu_entry_lan_v1 import body
from assets.c010_matched_exposure_training_v1 import clone
from assets.c010_matched_exposure_metrics_only_scope_v3 import EvaluationContext
if __name__=='__main__':clone(body(),EvaluationContext=EvaluationContext)()
