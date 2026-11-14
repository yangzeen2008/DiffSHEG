"""Independent unstarted-unit continuation: paths only; original physics reused."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from assets import measure_c010_current_four_corner_signed_support_v1 as W
W.PREP=ROOT/'logs/c010_current_four_corner_signed_support_CPU_20261109_v2'
W.RUN=ROOT/'logs/c010_current_four_corner_signed_support_real_LAN_20261109_once_v2'
W.START=time.monotonic()
if __name__=='__main__':W.main()
