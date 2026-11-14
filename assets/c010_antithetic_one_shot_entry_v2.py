"""Independent v2 role entry; no activation is created by this file."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from assets import c010_antithetic_one_shot_bridge_v2 as B


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--owned-child':B.child_main(sys.argv[2])
    else:
        B.B.O.require(not sys.argv[1:],'Exact independent v2 observation arguments')
        B.owner_main()
